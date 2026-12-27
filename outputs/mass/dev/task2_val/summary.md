# DENEME: val üzerinde prova, sonuç DEĞİLDİR

GA = güven aralığı (hasta bazlı bootstrap). İncelemeye bırakılan vakalar doğru sayılmaz.

## Ana karşılaştırma: clean, entropi %20

- Deterministik: kalan hata 0.258; rastgele 0.257 (0.210–0.306); aralığın altında: hayır.
- MC Dropout: kalan hata 0.226; rastgele 0.269 (0.210–0.307); aralığın altında: hayır.
- Bayesçi katman: kalan hata 0.258; rastgele 0.321 (0.274–0.371); aralığın altında: evet.

## Ana tablo

| Koşul | Model | AUROC (%95 GA) | Dengeli doğruluk (%95 GA) | Brier (%95 GA) | Kaçan malign | Yanlış alarm | Hata, tümü | Hata, entropi %20 | Rastgele %20 (aralık) | Kaçan malign, %20 sonrası |
|---|---|---|---|---|---|---|---|---|---|---|
| Temiz | Deterministik | 0.770 (0.655–0.871) | 0.737 (0.630–0.835) | 0.195 (0.160–0.231) | 10/45 | 10/33 | 0.256 | 0.258 | 0.257 (0.210–0.306) | 9 |
| Temiz | MC Dropout | 0.775 (0.662–0.877) | 0.714 (0.606–0.815) | 0.194 (0.160–0.231) | 8/45 | 13/33 | 0.269 | 0.226 | 0.269 (0.210–0.307) | 8 |
| Temiz | Bayesçi katman | 0.732 (0.609–0.838) | 0.702 (0.593–0.798) | 0.207 (0.166–0.251) | 20/45 | 5/33 | 0.321 | 0.258 | 0.321 (0.274–0.371) | 11 |
| Temiz | Deterministik (kalibre) | 0.770 (0.655–0.871) | 0.737 (0.630–0.835) | 0.193 (0.147–0.240) | 10/45 | 10/33 | 0.256 | – | – | – |
| Blur sigma 2 | Deterministik | 0.737 (0.617–0.846) | 0.574 (0.511–0.638) | 0.271 (0.219–0.325) | 37/45 | 1/33 | 0.487 | 0.419 | 0.488 (0.435–0.548) | 26 |
| Blur sigma 2 | MC Dropout | 0.737 (0.616–0.842) | 0.628 (0.531–0.718) | 0.268 (0.218–0.320) | 28/45 | 4/33 | 0.410 | 0.452 | 0.411 (0.355–0.468) | 28 |
| Blur sigma 2 | Bayesçi katman | 0.772 (0.659–0.868) | 0.633 (0.569–0.698) | 0.219 (0.182–0.256) | 33/45 | 0/33 | 0.423 | 0.355 | 0.424 (0.371–0.484) | 22 |
| Blur sigma 2 | Deterministik (kalibre) | 0.737 (0.617–0.846) | 0.574 (0.511–0.638) | 0.301 (0.236–0.370) | 37/45 | 1/33 | 0.487 | – | – | – |

## performance

| condition | model | density_group | n | malignant | auroc | balanced_accuracy | sensitivity | specificity | error_rate | tp | fn | tn | fp | brier | auroc_lo | auroc_hi | balanced_accuracy_lo | balanced_accuracy_hi | sensitivity_lo | sensitivity_hi | specificity_lo | specificity_hi | error_rate_lo | error_rate_hi | brier_lo | brier_hi | auroc_bootstrap_valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | deterministic | all | 78 | 45 | 0.770 | 0.737 | 0.778 | 0.697 | 0.256 | 35 | 10 | 23 | 10 | 0.195 | 0.655 | 0.871 | 0.630 | 0.835 | 0.651 | 0.894 | 0.526 | 0.848 | 0.166 | 0.359 | 0.160 | 0.231 | 2000 |
| clean | deterministic | low | 52 | 30 | 0.800 | 0.730 | 0.733 | 0.727 | 0.269 | 22 | 8 | 16 | 6 | 0.180 | 0.668 | 0.913 | 0.600 | 0.852 | 0.560 | 0.889 | 0.526 | 0.909 | 0.152 | 0.400 | 0.139 | 0.226 | 2000 |
| clean | deterministic | high | 26 | 15 | 0.673 | 0.752 | 0.867 | 0.636 | 0.231 | 13 | 2 | 7 | 4 | 0.223 | 0.424 | 0.896 | 0.563 | 0.909 | 0.667 | 1.000 | 0.300 | 0.909 | 0.083 | 0.407 | 0.164 | 0.287 | 2000 |
| clean | mc_dropout | all | 78 | 45 | 0.775 | 0.714 | 0.822 | 0.606 | 0.269 | 37 | 8 | 20 | 13 | 0.194 | 0.662 | 0.877 | 0.606 | 0.815 | 0.705 | 0.927 | 0.425 | 0.774 | 0.167 | 0.372 | 0.160 | 0.231 | 2000 |
| clean | mc_dropout | low | 52 | 30 | 0.808 | 0.741 | 0.800 | 0.682 | 0.250 | 24 | 6 | 15 | 7 | 0.182 | 0.679 | 0.919 | 0.612 | 0.862 | 0.643 | 0.929 | 0.474 | 0.870 | 0.136 | 0.380 | 0.141 | 0.226 | 2000 |
| clean | mc_dropout | high | 26 | 15 | 0.691 | 0.661 | 0.867 | 0.455 | 0.308 | 13 | 2 | 5 | 6 | 0.220 | 0.449 | 0.912 | 0.467 | 0.833 | 0.667 | 1.000 | 0.125 | 0.769 | 0.133 | 0.500 | 0.162 | 0.286 | 2000 |
| clean | bayes | all | 78 | 45 | 0.732 | 0.702 | 0.556 | 0.848 | 0.321 | 25 | 20 | 28 | 5 | 0.207 | 0.609 | 0.838 | 0.593 | 0.798 | 0.405 | 0.703 | 0.700 | 0.966 | 0.218 | 0.436 | 0.166 | 0.251 | 2000 |
| clean | bayes | low | 52 | 30 | 0.779 | 0.732 | 0.600 | 0.864 | 0.288 | 18 | 12 | 19 | 3 | 0.190 | 0.630 | 0.898 | 0.603 | 0.845 | 0.414 | 0.783 | 0.700 | 1.000 | 0.167 | 0.426 | 0.141 | 0.246 | 2000 |
| clean | bayes | high | 26 | 15 | 0.636 | 0.642 | 0.467 | 0.818 | 0.385 | 7 | 8 | 9 | 2 | 0.240 | 0.388 | 0.850 | 0.450 | 0.809 | 0.214 | 0.733 | 0.538 | 1.000 | 0.200 | 0.581 | 0.171 | 0.313 | 2000 |
| clean | deterministic_calibrated | all | 78 | 45 | 0.770 | 0.737 | 0.778 | 0.697 | 0.256 | 35 | 10 | 23 | 10 | 0.193 | 0.655 | 0.871 | 0.630 | 0.835 | 0.651 | 0.894 | 0.526 | 0.848 | 0.166 | 0.359 | 0.147 | 0.240 | 2000 |
| clean | deterministic_calibrated | low | 52 | 30 | 0.800 | 0.730 | 0.733 | 0.727 | 0.269 | 22 | 8 | 16 | 6 | 0.179 | 0.668 | 0.913 | 0.600 | 0.852 | 0.560 | 0.889 | 0.526 | 0.909 | 0.152 | 0.400 | 0.126 | 0.237 | 2000 |
| clean | deterministic_calibrated | high | 26 | 15 | 0.673 | 0.752 | 0.867 | 0.636 | 0.231 | 13 | 2 | 7 | 4 | 0.222 | 0.424 | 0.896 | 0.563 | 0.909 | 0.667 | 1.000 | 0.300 | 0.909 | 0.083 | 0.407 | 0.145 | 0.306 | 2000 |
| blur2 | deterministic | all | 78 | 45 | 0.737 | 0.574 | 0.178 | 0.970 | 0.487 | 8 | 37 | 32 | 1 | 0.271 | 0.617 | 0.846 | 0.511 | 0.638 | 0.071 | 0.298 | 0.900 | 1.000 | 0.372 | 0.603 | 0.219 | 0.325 | 2000 |
| blur2 | deterministic | low | 52 | 30 | 0.811 | 0.611 | 0.267 | 0.955 | 0.442 | 8 | 22 | 21 | 1 | 0.226 | 0.680 | 0.921 | 0.518 | 0.706 | 0.111 | 0.438 | 0.846 | 1.000 | 0.308 | 0.577 | 0.177 | 0.277 | 2000 |
| blur2 | deterministic | high | 26 | 15 | 0.600 | 0.500 | 0.000 | 1.000 | 0.577 | 0 | 15 | 11 | 0 | 0.360 | 0.353 | 0.840 | 0.500 | 0.500 | 0.000 | 0.000 | 1.000 | 1.000 | 0.382 | 0.769 | 0.247 | 0.473 | 2000 |
| blur2 | mc_dropout | all | 78 | 45 | 0.737 | 0.628 | 0.378 | 0.879 | 0.410 | 17 | 28 | 29 | 4 | 0.268 | 0.616 | 0.842 | 0.531 | 0.718 | 0.234 | 0.522 | 0.759 | 0.971 | 0.308 | 0.526 | 0.218 | 0.320 | 2000 |
| blur2 | mc_dropout | low | 52 | 30 | 0.814 | 0.698 | 0.533 | 0.864 | 0.327 | 16 | 14 | 19 | 3 | 0.225 | 0.683 | 0.920 | 0.576 | 0.814 | 0.345 | 0.714 | 0.706 | 1.000 | 0.204 | 0.460 | 0.177 | 0.276 | 2000 |
| blur2 | mc_dropout | high | 26 | 15 | 0.606 | 0.488 | 0.067 | 0.909 | 0.577 | 1 | 14 | 10 | 1 | 0.354 | 0.358 | 0.841 | 0.375 | 0.588 | 0.000 | 0.214 | 0.700 | 1.000 | 0.375 | 0.767 | 0.242 | 0.465 | 2000 |
| blur2 | bayes | all | 78 | 45 | 0.772 | 0.633 | 0.267 | 1.000 | 0.423 | 12 | 33 | 33 | 0 | 0.219 | 0.659 | 0.868 | 0.569 | 0.698 | 0.139 | 0.396 | 1.000 | 1.000 | 0.308 | 0.538 | 0.182 | 0.256 | 2000 |
| blur2 | bayes | low | 52 | 30 | 0.867 | 0.700 | 0.400 | 1.000 | 0.346 | 12 | 18 | 22 | 0 | 0.183 | 0.752 | 0.954 | 0.613 | 0.790 | 0.226 | 0.581 | 1.000 | 1.000 | 0.217 | 0.480 | 0.145 | 0.224 | 2000 |
| blur2 | bayes | high | 26 | 15 | 0.564 | 0.500 | 0.000 | 1.000 | 0.577 | 0 | 15 | 11 | 0 | 0.289 | 0.325 | 0.806 | 0.500 | 0.500 | 0.000 | 0.000 | 1.000 | 1.000 | 0.382 | 0.769 | 0.218 | 0.356 | 2000 |
| blur2 | deterministic_calibrated | all | 78 | 45 | 0.737 | 0.574 | 0.178 | 0.970 | 0.487 | 8 | 37 | 32 | 1 | 0.301 | 0.617 | 0.846 | 0.511 | 0.638 | 0.071 | 0.298 | 0.900 | 1.000 | 0.372 | 0.603 | 0.236 | 0.370 | 2000 |
| blur2 | deterministic_calibrated | low | 52 | 30 | 0.811 | 0.611 | 0.267 | 0.955 | 0.442 | 8 | 22 | 21 | 1 | 0.242 | 0.680 | 0.921 | 0.518 | 0.706 | 0.111 | 0.438 | 0.846 | 1.000 | 0.308 | 0.577 | 0.178 | 0.308 | 2000 |
| blur2 | deterministic_calibrated | high | 26 | 15 | 0.600 | 0.500 | 0.000 | 1.000 | 0.577 | 0 | 15 | 11 | 0 | 0.419 | 0.353 | 0.840 | 0.500 | 0.500 | 0.000 | 0.000 | 1.000 | 1.000 | 0.382 | 0.769 | 0.276 | 0.561 | 2000 |

## review

| condition | model | uncertainty | density_group | n | malignant | primary | error_rate_without_review | missed_without_review | reviewed | decided_rate | kept_errors | kept_error_rate | missed_malignant | reviewed_that_are_errors | reviewed_error_share | random_error_mean | random_error_lo | random_error_hi | random_missed_mean | random_missed_lo | random_missed_hi | kept_error_rate_lo | kept_error_rate_hi | error_reduction | error_reduction_lo | error_reduction_hi | below_random_range | error_detection_auroc | error_detection_auroc_lo | error_detection_auroc_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | deterministic | entropy | all | 78 | 45 | True | 0.256 | 10 | 16 | 0.795 | 16 | 0.258 | 9 | 4 | 0.250 | 0.257 | 0.210 | 0.306 | 8.000 | 6.000 | 10.000 | 0.145 | 0.371 | -0.002 | -0.044 | 0.060 | False | 0.587 | 0.452 | 0.723 |
| clean | deterministic | entropy | low | 52 | 30 | False | 0.269 | 8 | 10 | 0.808 | 10 | 0.238 | 7 | 4 | 0.400 | 0.269 | 0.205 | 0.326 | 6.404 | 4.000 | 8.000 | 0.100 | 0.372 | 0.031 | -0.021 | 0.111 | False | nan | nan | nan |
| clean | deterministic | entropy | high | 26 | 15 | False | 0.231 | 2 | 6 | 0.769 | 6 | 0.300 | 2 | 0 | 0.000 | 0.231 | 0.143 | 0.300 | 1.596 | 0.000 | 2.000 | 0.105 | 0.529 | -0.069 | -0.156 | -0.008 | False | nan | nan | nan |
| clean | deterministic | threshold_distance | all | 78 | 45 | False | 0.256 | 10 | 16 | 0.795 | 16 | 0.258 | 8 | 4 | 0.250 | 0.257 | 0.210 | 0.306 | 8.000 | 6.000 | 10.000 | 0.145 | 0.371 | -0.002 | -0.047 | 0.063 | False | 0.584 | 0.446 | 0.722 |
| clean | deterministic | threshold_distance | low | 52 | 30 | False | 0.269 | 8 | 10 | 0.808 | 10 | 0.238 | 6 | 4 | 0.400 | 0.269 | 0.205 | 0.326 | 6.404 | 4.000 | 8.000 | 0.093 | 0.381 | 0.031 | -0.030 | 0.117 | False | nan | nan | nan |
| clean | deterministic | threshold_distance | high | 26 | 15 | False | 0.231 | 2 | 6 | 0.769 | 6 | 0.300 | 2 | 0 | 0.000 | 0.231 | 0.143 | 0.300 | 1.596 | 0.000 | 2.000 | 0.111 | 0.526 | -0.069 | -0.149 | -0.017 | False | nan | nan | nan |
| clean | mc_dropout | entropy | all | 78 | 45 | True | 0.269 | 8 | 16 | 0.795 | 14 | 0.226 | 8 | 7 | 0.438 | 0.269 | 0.210 | 0.307 | 6.371 | 4.000 | 8.000 | 0.129 | 0.339 | 0.043 | -0.017 | 0.095 | False | 0.621 | 0.475 | 0.760 |
| clean | mc_dropout | entropy | low | 52 | 30 | False | 0.250 | 6 | 9 | 0.827 | 9 | 0.209 | 6 | 4 | 0.444 | 0.249 | 0.190 | 0.302 | 4.775 | 3.000 | 6.000 | 0.093 | 0.356 | 0.041 | -0.025 | 0.105 | False | nan | nan | nan |
| clean | mc_dropout | entropy | high | 26 | 15 | False | 0.308 | 2 | 7 | 0.731 | 5 | 0.263 | 2 | 3 | 0.429 | 0.307 | 0.211 | 0.400 | 1.596 | 0.000 | 2.000 | 0.071 | 0.500 | 0.045 | -0.083 | 0.170 | False | nan | nan | nan |
| clean | mc_dropout | threshold_distance | all | 78 | 45 | False | 0.269 | 8 | 16 | 0.795 | 15 | 0.242 | 4 | 6 | 0.375 | 0.269 | 0.210 | 0.307 | 6.371 | 4.000 | 8.000 | 0.129 | 0.339 | 0.027 | -0.018 | 0.092 | False | 0.627 | 0.490 | 0.762 |
| clean | mc_dropout | threshold_distance | low | 52 | 30 | False | 0.250 | 6 | 13 | 0.750 | 8 | 0.205 | 2 | 5 | 0.385 | 0.249 | 0.190 | 0.302 | 4.775 | 3.000 | 6.000 | 0.087 | 0.350 | 0.045 | -0.032 | 0.124 | False | nan | nan | nan |
| clean | mc_dropout | threshold_distance | high | 26 | 15 | False | 0.308 | 2 | 3 | 0.885 | 7 | 0.304 | 2 | 1 | 0.333 | 0.307 | 0.211 | 0.400 | 1.596 | 0.000 | 2.000 | 0.095 | 0.476 | 0.003 | -0.042 | 0.133 | False | nan | nan | nan |
| clean | mc_dropout | std | all | 78 | 45 | False | 0.269 | 8 | 16 | 0.795 | 16 | 0.258 | 6 | 5 | 0.312 | 0.269 | 0.210 | 0.307 | 6.371 | 4.000 | 8.000 | 0.161 | 0.387 | 0.011 | -0.047 | 0.056 | False | 0.505 | 0.359 | 0.644 |
| clean | mc_dropout | std | low | 52 | 30 | False | 0.250 | 6 | 12 | 0.769 | 10 | 0.250 | 5 | 3 | 0.250 | 0.249 | 0.190 | 0.302 | 4.775 | 3.000 | 6.000 | 0.128 | 0.413 | 0.000 | -0.069 | 0.061 | False | nan | nan | nan |
| clean | mc_dropout | std | high | 26 | 15 | False | 0.308 | 2 | 4 | 0.846 | 6 | 0.273 | 1 | 2 | 0.500 | 0.307 | 0.211 | 0.400 | 1.596 | 0.000 | 2.000 | 0.105 | 0.500 | 0.035 | -0.060 | 0.123 | False | nan | nan | nan |
| clean | bayes | entropy | all | 78 | 45 | True | 0.321 | 20 | 16 | 0.795 | 16 | 0.258 | 11 | 9 | 0.562 | 0.321 | 0.274 | 0.371 | 15.914 | 13.000 | 19.000 | 0.145 | 0.387 | 0.062 | 0.001 | 0.114 | True | 0.660 | 0.522 | 0.783 |
| clean | bayes | entropy | low | 52 | 30 | False | 0.288 | 12 | 10 | 0.808 | 9 | 0.214 | 6 | 6 | 0.600 | 0.289 | 0.225 | 0.350 | 9.558 | 7.000 | 12.000 | 0.103 | 0.366 | 0.074 | -0.001 | 0.138 | True | nan | nan | nan |
| clean | bayes | entropy | high | 26 | 15 | False | 0.385 | 8 | 6 | 0.769 | 7 | 0.350 | 5 | 3 | 0.500 | 0.385 | 0.286 | 0.476 | 6.356 | 4.000 | 8.000 | 0.118 | 0.571 | 0.035 | -0.067 | 0.173 | False | nan | nan | nan |
| clean | bayes | threshold_distance | all | 78 | 45 | False | 0.321 | 20 | 16 | 0.795 | 22 | 0.355 | 18 | 3 | 0.188 | 0.321 | 0.274 | 0.371 | 15.914 | 13.000 | 19.000 | 0.226 | 0.484 | -0.034 | -0.073 | 0.030 | False | 0.499 | 0.367 | 0.627 |
| clean | bayes | threshold_distance | low | 52 | 30 | False | 0.288 | 12 | 6 | 0.885 | 15 | 0.326 | 12 | 0 | 0.000 | 0.289 | 0.225 | 0.350 | 9.558 | 7.000 | 12.000 | 0.178 | 0.467 | -0.038 | -0.063 | 0.013 | False | nan | nan | nan |
| clean | bayes | threshold_distance | high | 26 | 15 | False | 0.385 | 8 | 10 | 0.615 | 7 | 0.438 | 6 | 3 | 0.300 | 0.385 | 0.286 | 0.476 | 6.356 | 4.000 | 8.000 | 0.188 | 0.667 | -0.053 | -0.198 | 0.111 | False | nan | nan | nan |
| clean | bayes | std | all | 78 | 45 | False | 0.321 | 20 | 16 | 0.795 | 17 | 0.274 | 12 | 8 | 0.500 | 0.321 | 0.274 | 0.371 | 15.914 | 13.000 | 19.000 | 0.161 | 0.403 | 0.046 | -0.018 | 0.101 | False | 0.602 | 0.467 | 0.735 |
| clean | bayes | std | low | 52 | 30 | False | 0.288 | 12 | 13 | 0.750 | 8 | 0.205 | 5 | 7 | 0.538 | 0.289 | 0.225 | 0.350 | 9.558 | 7.000 | 12.000 | 0.086 | 0.368 | 0.083 | -0.004 | 0.159 | True | nan | nan | nan |
| clean | bayes | std | high | 26 | 15 | False | 0.385 | 8 | 3 | 0.885 | 9 | 0.391 | 7 | 1 | 0.333 | 0.385 | 0.286 | 0.476 | 6.356 | 4.000 | 8.000 | 0.190 | 0.609 | -0.007 | -0.085 | 0.083 | False | nan | nan | nan |
| blur2 | deterministic | entropy | all | 78 | 45 | False | 0.487 | 37 | 16 | 0.795 | 26 | 0.419 | 26 | 12 | 0.750 | 0.488 | 0.435 | 0.548 | 29.483 | 26.000 | 33.000 | 0.290 | 0.565 | 0.068 | 0.010 | 0.113 | True | 0.664 | 0.535 | 0.788 |
| blur2 | deterministic | entropy | low | 52 | 30 | False | 0.442 | 22 | 14 | 0.731 | 12 | 0.316 | 12 | 11 | 0.786 | 0.443 | 0.375 | 0.512 | 17.549 | 14.000 | 20.000 | 0.171 | 0.490 | 0.127 | 0.032 | 0.191 | True | nan | nan | nan |
| blur2 | deterministic | entropy | high | 26 | 15 | False | 0.577 | 15 | 2 | 0.923 | 14 | 0.583 | 14 | 1 | 0.500 | 0.578 | 0.474 | 0.667 | 11.934 | 9.000 | 14.000 | 0.364 | 0.783 | -0.006 | -0.065 | 0.063 | False | nan | nan | nan |
| blur2 | deterministic | threshold_distance | all | 78 | 45 | False | 0.487 | 37 | 16 | 0.795 | 25 | 0.403 | 25 | 13 | 0.812 | 0.488 | 0.435 | 0.548 | 29.483 | 26.000 | 33.000 | 0.290 | 0.548 | 0.084 | 0.017 | 0.119 | True | 0.673 | 0.545 | 0.793 |
| blur2 | deterministic | threshold_distance | low | 52 | 30 | False | 0.442 | 22 | 13 | 0.750 | 12 | 0.308 | 12 | 11 | 0.846 | 0.443 | 0.375 | 0.512 | 17.549 | 14.000 | 20.000 | 0.171 | 0.476 | 0.135 | 0.046 | 0.197 | True | nan | nan | nan |
| blur2 | deterministic | threshold_distance | high | 26 | 15 | False | 0.577 | 15 | 3 | 0.885 | 13 | 0.565 | 13 | 2 | 0.667 | 0.578 | 0.474 | 0.667 | 11.934 | 9.000 | 14.000 | 0.364 | 0.778 | 0.012 | -0.065 | 0.067 | False | nan | nan | nan |
| blur2 | mc_dropout | entropy | all | 78 | 45 | False | 0.410 | 28 | 16 | 0.795 | 28 | 0.452 | 28 | 4 | 0.250 | 0.411 | 0.355 | 0.468 | 22.306 | 19.000 | 26.000 | 0.306 | 0.565 | -0.041 | -0.077 | 0.043 | False | 0.533 | 0.399 | 0.665 |
| blur2 | mc_dropout | entropy | low | 52 | 30 | False | 0.327 | 14 | 14 | 0.731 | 14 | 0.368 | 14 | 3 | 0.214 | 0.327 | 0.256 | 0.390 | 11.176 | 8.000 | 14.000 | 0.182 | 0.488 | -0.041 | -0.090 | 0.086 | False | nan | nan | nan |
| blur2 | mc_dropout | entropy | high | 26 | 15 | False | 0.577 | 14 | 2 | 0.923 | 14 | 0.583 | 14 | 1 | 0.500 | 0.579 | 0.476 | 0.682 | 11.130 | 8.000 | 14.000 | 0.375 | 0.789 | -0.006 | -0.065 | 0.055 | False | nan | nan | nan |
| blur2 | mc_dropout | threshold_distance | all | 78 | 45 | False | 0.410 | 28 | 16 | 0.795 | 24 | 0.387 | 23 | 8 | 0.500 | 0.411 | 0.355 | 0.468 | 22.306 | 19.000 | 26.000 | 0.274 | 0.516 | 0.023 | -0.031 | 0.082 | False | 0.607 | 0.473 | 0.733 |
| blur2 | mc_dropout | threshold_distance | low | 52 | 30 | False | 0.327 | 14 | 13 | 0.750 | 11 | 0.282 | 10 | 6 | 0.462 | 0.327 | 0.256 | 0.390 | 11.176 | 8.000 | 14.000 | 0.136 | 0.429 | 0.045 | -0.025 | 0.138 | False | nan | nan | nan |
| blur2 | mc_dropout | threshold_distance | high | 26 | 15 | False | 0.577 | 14 | 3 | 0.885 | 13 | 0.565 | 13 | 2 | 0.667 | 0.579 | 0.476 | 0.682 | 11.130 | 8.000 | 14.000 | 0.360 | 0.778 | 0.012 | -0.057 | 0.074 | False | nan | nan | nan |
| blur2 | mc_dropout | std | all | 78 | 45 | False | 0.410 | 28 | 16 | 0.795 | 26 | 0.419 | 22 | 6 | 0.375 | 0.411 | 0.355 | 0.468 | 22.306 | 19.000 | 26.000 | 0.290 | 0.533 | -0.009 | -0.057 | 0.058 | False | 0.588 | 0.463 | 0.715 |
| blur2 | mc_dropout | std | low | 52 | 30 | False | 0.327 | 14 | 13 | 0.750 | 13 | 0.333 | 10 | 4 | 0.308 | 0.327 | 0.256 | 0.390 | 11.176 | 8.000 | 14.000 | 0.171 | 0.477 | -0.006 | -0.072 | 0.087 | False | nan | nan | nan |
| blur2 | mc_dropout | std | high | 26 | 15 | False | 0.577 | 14 | 3 | 0.885 | 13 | 0.565 | 12 | 2 | 0.667 | 0.579 | 0.476 | 0.682 | 11.130 | 8.000 | 14.000 | 0.348 | 0.762 | 0.012 | -0.049 | 0.093 | False | nan | nan | nan |
| blur2 | bayes | entropy | all | 78 | 45 | False | 0.423 | 33 | 16 | 0.795 | 22 | 0.355 | 22 | 11 | 0.688 | 0.424 | 0.371 | 0.484 | 26.315 | 23.000 | 30.000 | 0.226 | 0.468 | 0.068 | 0.020 | 0.129 | True | 0.719 | 0.601 | 0.834 |
| blur2 | bayes | entropy | low | 52 | 30 | False | 0.346 | 18 | 10 | 0.808 | 11 | 0.262 | 11 | 7 | 0.700 | 0.348 | 0.275 | 0.410 | 14.381 | 11.000 | 17.000 | 0.118 | 0.395 | 0.084 | 0.025 | 0.170 | True | nan | nan | nan |
| blur2 | bayes | entropy | high | 26 | 15 | False | 0.577 | 15 | 6 | 0.769 | 11 | 0.550 | 11 | 4 | 0.667 | 0.578 | 0.474 | 0.667 | 11.934 | 9.000 | 14.000 | 0.304 | 0.773 | 0.027 | -0.074 | 0.146 | False | nan | nan | nan |
| blur2 | bayes | threshold_distance | all | 78 | 45 | False | 0.423 | 33 | 16 | 0.795 | 27 | 0.435 | 27 | 6 | 0.375 | 0.424 | 0.371 | 0.484 | 26.315 | 23.000 | 30.000 | 0.306 | 0.565 | -0.012 | -0.070 | 0.043 | False | 0.552 | 0.427 | 0.677 |
| blur2 | bayes | threshold_distance | low | 52 | 30 | False | 0.346 | 18 | 11 | 0.788 | 15 | 0.366 | 15 | 3 | 0.273 | 0.348 | 0.275 | 0.410 | 14.381 | 11.000 | 17.000 | 0.205 | 0.512 | -0.020 | -0.084 | 0.064 | False | nan | nan | nan |
| blur2 | bayes | threshold_distance | high | 26 | 15 | False | 0.577 | 15 | 5 | 0.808 | 12 | 0.571 | 12 | 3 | 0.600 | 0.578 | 0.474 | 0.667 | 11.934 | 9.000 | 14.000 | 0.370 | 0.800 | 0.005 | -0.101 | 0.083 | False | nan | nan | nan |
| blur2 | bayes | std | all | 78 | 45 | False | 0.423 | 33 | 16 | 0.795 | 24 | 0.387 | 24 | 9 | 0.562 | 0.424 | 0.371 | 0.484 | 26.315 | 23.000 | 30.000 | 0.274 | 0.516 | 0.036 | -0.038 | 0.087 | False | 0.620 | 0.493 | 0.743 |
| blur2 | bayes | std | low | 52 | 30 | False | 0.346 | 18 | 13 | 0.750 | 11 | 0.282 | 11 | 7 | 0.538 | 0.348 | 0.275 | 0.410 | 14.381 | 11.000 | 17.000 | 0.154 | 0.447 | 0.064 | -0.038 | 0.132 | False | nan | nan | nan |
| blur2 | bayes | std | high | 26 | 15 | False | 0.577 | 15 | 3 | 0.885 | 13 | 0.565 | 13 | 2 | 0.667 | 0.578 | 0.474 | 0.667 | 11.934 | 9.000 | 14.000 | 0.357 | 0.773 | 0.012 | -0.065 | 0.086 | False | nan | nan | nan |

## blur_differences

| model | density_group | n | malignant | measure | clean | blur2 | difference | lo | hi | difference_shown |
|---|---|---|---|---|---|---|---|---|---|---|
| deterministic | all | 78 | 45 | auroc | 0.770 | 0.737 | -0.032 | -0.157 | 0.089 | False |
| deterministic | all | 78 | 45 | balanced_accuracy | 0.737 | 0.574 | -0.164 | -0.269 | -0.051 | True |
| deterministic | all | 78 | 45 | sensitivity | 0.778 | 0.178 | -0.600 | -0.739 | -0.455 | True |
| deterministic | all | 78 | 45 | specificity | 0.697 | 0.970 | 0.273 | 0.125 | 0.438 | True |
| deterministic | all | 78 | 45 | error_rate | 0.256 | 0.487 | 0.231 | 0.090 | 0.372 | True |
| deterministic | all | 78 | 45 | brier | 0.195 | 0.271 | 0.076 | 0.017 | 0.133 | True |
| deterministic | low | 52 | 30 | auroc | 0.800 | 0.811 | 0.011 | -0.131 | 0.151 | False |
| deterministic | low | 52 | 30 | balanced_accuracy | 0.730 | 0.611 | -0.120 | -0.247 | 0.011 | False |
| deterministic | low | 52 | 30 | sensitivity | 0.733 | 0.267 | -0.467 | -0.645 | -0.289 | True |
| deterministic | low | 52 | 30 | specificity | 0.727 | 0.955 | 0.227 | 0.056 | 0.423 | True |
| deterministic | low | 52 | 30 | error_rate | 0.269 | 0.442 | 0.173 | 0.017 | 0.327 | True |
| deterministic | low | 52 | 30 | brier | 0.180 | 0.226 | 0.046 | -0.017 | 0.106 | False |
| deterministic | high | 26 | 15 | auroc | 0.673 | 0.600 | -0.073 | -0.343 | 0.207 | False |
| deterministic | high | 26 | 15 | balanced_accuracy | 0.752 | 0.500 | -0.252 | -0.409 | -0.063 | True |
| deterministic | high | 26 | 15 | sensitivity | 0.867 | 0.000 | -0.867 | -1.000 | -0.667 | True |
| deterministic | high | 26 | 15 | specificity | 0.636 | 1.000 | 0.364 | 0.091 | 0.700 | True |
| deterministic | high | 26 | 15 | error_rate | 0.231 | 0.577 | 0.346 | 0.045 | 0.621 | True |
| deterministic | high | 26 | 15 | brier | 0.223 | 0.360 | 0.137 | 0.013 | 0.256 | True |
| mc_dropout | all | 78 | 45 | auroc | 0.775 | 0.737 | -0.038 | -0.160 | 0.079 | False |
| mc_dropout | all | 78 | 45 | balanced_accuracy | 0.714 | 0.628 | -0.086 | -0.203 | 0.037 | False |
| mc_dropout | all | 78 | 45 | sensitivity | 0.822 | 0.378 | -0.444 | -0.615 | -0.262 | True |
| mc_dropout | all | 78 | 45 | specificity | 0.606 | 0.879 | 0.273 | 0.133 | 0.440 | True |
| mc_dropout | all | 78 | 45 | error_rate | 0.269 | 0.410 | 0.141 | 0.000 | 0.282 | False |
| mc_dropout | all | 78 | 45 | brier | 0.194 | 0.268 | 0.074 | 0.017 | 0.130 | True |
| mc_dropout | low | 52 | 30 | auroc | 0.808 | 0.814 | 0.006 | -0.128 | 0.140 | False |
| mc_dropout | low | 52 | 30 | balanced_accuracy | 0.741 | 0.698 | -0.042 | -0.181 | 0.102 | False |
| mc_dropout | low | 52 | 30 | sensitivity | 0.800 | 0.533 | -0.267 | -0.500 | -0.036 | True |
| mc_dropout | low | 52 | 30 | specificity | 0.682 | 0.864 | 0.182 | 0.043 | 0.364 | True |
| mc_dropout | low | 52 | 30 | error_rate | 0.250 | 0.327 | 0.077 | -0.085 | 0.234 | False |
| mc_dropout | low | 52 | 30 | brier | 0.182 | 0.225 | 0.043 | -0.016 | 0.103 | False |
| mc_dropout | high | 26 | 15 | auroc | 0.691 | 0.606 | -0.085 | -0.343 | 0.188 | False |
| mc_dropout | high | 26 | 15 | balanced_accuracy | 0.661 | 0.488 | -0.173 | -0.342 | 0.026 | False |
| mc_dropout | high | 26 | 15 | sensitivity | 0.867 | 0.067 | -0.800 | -1.000 | -0.571 | True |
| mc_dropout | high | 26 | 15 | specificity | 0.455 | 0.909 | 0.455 | 0.154 | 0.778 | True |
| mc_dropout | high | 26 | 15 | error_rate | 0.308 | 0.577 | 0.269 | -0.040 | 0.552 | False |
| mc_dropout | high | 26 | 15 | brier | 0.220 | 0.354 | 0.134 | 0.013 | 0.249 | True |
| bayes | all | 78 | 45 | auroc | 0.732 | 0.772 | 0.040 | -0.060 | 0.146 | False |
| bayes | all | 78 | 45 | balanced_accuracy | 0.702 | 0.633 | -0.069 | -0.169 | 0.038 | False |
| bayes | all | 78 | 45 | sensitivity | 0.556 | 0.267 | -0.289 | -0.452 | -0.136 | True |
| bayes | all | 78 | 45 | specificity | 0.848 | 1.000 | 0.152 | 0.034 | 0.300 | True |
| bayes | all | 78 | 45 | error_rate | 0.321 | 0.423 | 0.103 | -0.013 | 0.218 | False |
| bayes | all | 78 | 45 | brier | 0.207 | 0.219 | 0.012 | -0.032 | 0.054 | False |
| bayes | low | 52 | 30 | auroc | 0.779 | 0.867 | 0.088 | -0.013 | 0.211 | False |
| bayes | low | 52 | 30 | balanced_accuracy | 0.732 | 0.700 | -0.032 | -0.154 | 0.093 | False |
| bayes | low | 52 | 30 | sensitivity | 0.600 | 0.400 | -0.200 | -0.407 | 0.000 | False |
| bayes | low | 52 | 30 | specificity | 0.864 | 1.000 | 0.136 | 0.000 | 0.300 | False |
| bayes | low | 52 | 30 | error_rate | 0.288 | 0.346 | 0.058 | -0.074 | 0.196 | False |
| bayes | low | 52 | 30 | brier | 0.190 | 0.183 | -0.007 | -0.057 | 0.039 | False |
| bayes | high | 26 | 15 | auroc | 0.636 | 0.564 | -0.073 | -0.292 | 0.167 | False |
| bayes | high | 26 | 15 | balanced_accuracy | 0.642 | 0.500 | -0.142 | -0.309 | 0.050 | False |
| bayes | high | 26 | 15 | sensitivity | 0.467 | 0.000 | -0.467 | -0.733 | -0.214 | True |
| bayes | high | 26 | 15 | specificity | 0.818 | 1.000 | 0.182 | 0.000 | 0.462 | False |
| bayes | high | 26 | 15 | error_rate | 0.385 | 0.577 | 0.192 | -0.033 | 0.409 | False |
| bayes | high | 26 | 15 | brier | 0.240 | 0.289 | 0.049 | -0.034 | 0.134 | False |
| deterministic_calibrated | all | 78 | 45 | auroc | 0.770 | 0.737 | -0.032 | -0.157 | 0.089 | False |
| deterministic_calibrated | all | 78 | 45 | balanced_accuracy | 0.737 | 0.574 | -0.164 | -0.269 | -0.051 | True |
| deterministic_calibrated | all | 78 | 45 | sensitivity | 0.778 | 0.178 | -0.600 | -0.739 | -0.455 | True |
| deterministic_calibrated | all | 78 | 45 | specificity | 0.697 | 0.970 | 0.273 | 0.125 | 0.438 | True |
| deterministic_calibrated | all | 78 | 45 | error_rate | 0.256 | 0.487 | 0.231 | 0.090 | 0.372 | True |
| deterministic_calibrated | all | 78 | 45 | brier | 0.193 | 0.301 | 0.108 | 0.031 | 0.183 | True |
| deterministic_calibrated | low | 52 | 30 | auroc | 0.800 | 0.811 | 0.011 | -0.131 | 0.151 | False |
| deterministic_calibrated | low | 52 | 30 | balanced_accuracy | 0.730 | 0.611 | -0.120 | -0.247 | 0.011 | False |
| deterministic_calibrated | low | 52 | 30 | sensitivity | 0.733 | 0.267 | -0.467 | -0.645 | -0.289 | True |
| deterministic_calibrated | low | 52 | 30 | specificity | 0.727 | 0.955 | 0.227 | 0.056 | 0.423 | True |
| deterministic_calibrated | low | 52 | 30 | error_rate | 0.269 | 0.442 | 0.173 | 0.017 | 0.327 | True |
| deterministic_calibrated | low | 52 | 30 | brier | 0.179 | 0.242 | 0.063 | -0.017 | 0.142 | False |
| deterministic_calibrated | high | 26 | 15 | auroc | 0.673 | 0.600 | -0.073 | -0.343 | 0.207 | False |
| deterministic_calibrated | high | 26 | 15 | balanced_accuracy | 0.752 | 0.500 | -0.252 | -0.409 | -0.063 | True |
| deterministic_calibrated | high | 26 | 15 | sensitivity | 0.867 | 0.000 | -0.867 | -1.000 | -0.667 | True |
| deterministic_calibrated | high | 26 | 15 | specificity | 0.636 | 1.000 | 0.364 | 0.091 | 0.700 | True |
| deterministic_calibrated | high | 26 | 15 | error_rate | 0.231 | 0.577 | 0.346 | 0.045 | 0.621 | True |
| deterministic_calibrated | high | 26 | 15 | brier | 0.222 | 0.419 | 0.197 | 0.035 | 0.351 | True |

## method_differences

| condition | model_a | model_b | measure | a | b | difference | lo | hi | difference_shown |
|---|---|---|---|---|---|---|---|---|---|
| clean | mc_dropout | deterministic | auroc | 0.775 | 0.770 | 0.005 | -0.009 | 0.020 | False |
| clean | mc_dropout | deterministic | balanced_accuracy | 0.714 | 0.737 | -0.023 | -0.086 | 0.031 | False |
| clean | mc_dropout | deterministic | sensitivity | 0.822 | 0.778 | 0.044 | 0.000 | 0.114 | False |
| clean | mc_dropout | deterministic | specificity | 0.606 | 0.697 | -0.091 | -0.200 | 0.000 | False |
| clean | mc_dropout | deterministic | error_rate | 0.269 | 0.256 | 0.013 | -0.038 | 0.077 | False |
| clean | mc_dropout | deterministic | brier | 0.194 | 0.195 | -0.000 | -0.003 | 0.003 | False |
| clean | mc_dropout | deterministic | kept_error_rate_entropy20 | 0.226 | 0.258 | -0.032 | -0.065 | 0.016 | False |
| clean | mc_dropout | deterministic | error_detection_auroc_entropy | 0.621 | 0.587 | 0.034 | -0.063 | 0.135 | False |
| clean | bayes | deterministic | auroc | 0.732 | 0.770 | -0.038 | -0.095 | 0.014 | False |
| clean | bayes | deterministic | balanced_accuracy | 0.702 | 0.737 | -0.035 | -0.122 | 0.052 | False |
| clean | bayes | deterministic | sensitivity | 0.556 | 0.778 | -0.222 | -0.349 | -0.102 | True |
| clean | bayes | deterministic | specificity | 0.848 | 0.697 | 0.152 | 0.037 | 0.286 | True |
| clean | bayes | deterministic | error_rate | 0.321 | 0.256 | 0.064 | -0.038 | 0.167 | False |
| clean | bayes | deterministic | brier | 0.207 | 0.195 | 0.012 | -0.005 | 0.031 | False |
| clean | bayes | deterministic | kept_error_rate_entropy20 | 0.258 | 0.258 | 0.000 | -0.081 | 0.113 | False |
| clean | bayes | deterministic | error_detection_auroc_entropy | 0.660 | 0.587 | 0.073 | -0.078 | 0.224 | False |
| clean | bayes | mc_dropout | auroc | 0.732 | 0.775 | -0.043 | -0.100 | 0.006 | False |
| clean | bayes | mc_dropout | balanced_accuracy | 0.702 | 0.714 | -0.012 | -0.111 | 0.085 | False |
| clean | bayes | mc_dropout | sensitivity | 0.556 | 0.822 | -0.267 | -0.405 | -0.143 | True |
| clean | bayes | mc_dropout | specificity | 0.848 | 0.606 | 0.242 | 0.103 | 0.395 | True |
| clean | bayes | mc_dropout | error_rate | 0.321 | 0.269 | 0.051 | -0.064 | 0.167 | False |
| clean | bayes | mc_dropout | brier | 0.207 | 0.194 | 0.013 | -0.005 | 0.032 | False |
| clean | bayes | mc_dropout | kept_error_rate_entropy20 | 0.258 | 0.226 | 0.032 | -0.048 | 0.129 | False |
| clean | bayes | mc_dropout | error_detection_auroc_entropy | 0.660 | 0.621 | 0.039 | -0.130 | 0.208 | False |
| blur2 | mc_dropout | deterministic | auroc | 0.737 | 0.737 | 0.000 | -0.017 | 0.017 | False |
| blur2 | mc_dropout | deterministic | balanced_accuracy | 0.628 | 0.574 | 0.055 | -0.020 | 0.133 | False |
| blur2 | mc_dropout | deterministic | sensitivity | 0.378 | 0.178 | 0.200 | 0.089 | 0.326 | True |
| blur2 | mc_dropout | deterministic | specificity | 0.879 | 0.970 | -0.091 | -0.195 | 0.000 | False |
| blur2 | mc_dropout | deterministic | error_rate | 0.410 | 0.487 | -0.077 | -0.167 | 0.013 | False |
| blur2 | mc_dropout | deterministic | brier | 0.268 | 0.271 | -0.003 | -0.007 | 0.002 | False |
| blur2 | mc_dropout | deterministic | kept_error_rate_entropy20 | 0.452 | 0.419 | 0.032 | -0.065 | 0.048 | False |
| blur2 | mc_dropout | deterministic | error_detection_auroc_entropy | 0.533 | 0.664 | -0.131 | -0.270 | 0.012 | False |
| blur2 | bayes | deterministic | auroc | 0.772 | 0.737 | 0.034 | -0.064 | 0.128 | False |
| blur2 | bayes | deterministic | balanced_accuracy | 0.633 | 0.574 | 0.060 | 0.000 | 0.123 | False |
| blur2 | bayes | deterministic | sensitivity | 0.267 | 0.178 | 0.089 | 0.000 | 0.192 | False |
| blur2 | bayes | deterministic | specificity | 1.000 | 0.970 | 0.030 | 0.000 | 0.100 | False |
| blur2 | bayes | deterministic | error_rate | 0.423 | 0.487 | -0.064 | -0.128 | 0.000 | False |
| blur2 | bayes | deterministic | brier | 0.219 | 0.271 | -0.052 | -0.088 | -0.019 | True |
| blur2 | bayes | deterministic | kept_error_rate_entropy20 | 0.355 | 0.419 | -0.065 | -0.177 | 0.016 | False |
| blur2 | bayes | deterministic | error_detection_auroc_entropy | 0.719 | 0.664 | 0.055 | -0.077 | 0.182 | False |
| blur2 | bayes | mc_dropout | auroc | 0.772 | 0.737 | 0.034 | -0.065 | 0.127 | False |
| blur2 | bayes | mc_dropout | balanced_accuracy | 0.633 | 0.628 | 0.005 | -0.083 | 0.096 | False |
| blur2 | bayes | mc_dropout | sensitivity | 0.267 | 0.378 | -0.111 | -0.250 | 0.023 | False |
| blur2 | bayes | mc_dropout | specificity | 1.000 | 0.879 | 0.121 | 0.029 | 0.241 | True |
| blur2 | bayes | mc_dropout | error_rate | 0.423 | 0.410 | 0.013 | -0.077 | 0.115 | False |
| blur2 | bayes | mc_dropout | brier | 0.219 | 0.268 | -0.050 | -0.083 | -0.018 | True |
| blur2 | bayes | mc_dropout | kept_error_rate_entropy20 | 0.355 | 0.452 | -0.097 | -0.177 | 0.016 | False |
| blur2 | bayes | mc_dropout | error_detection_auroc_entropy | 0.719 | 0.533 | 0.187 | 0.011 | 0.364 | True |

## conformal

| condition | model | primary | q | density_group | n | malignant | covered | coverage | mean_set_size | only_benign | only_malignant | both | empty | coverage_lo | coverage_hi | mean_set_size_lo | mean_set_size_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | deterministic | True | 0.679 | all | 78 | 45 | 73 | 0.936 | 1.641 | 11 | 17 | 50 | 0 | 0.872 | 0.987 | 1.538 | 1.744 |
| blur2 | deterministic | True | 0.679 | all | 78 | 45 | 60 | 0.769 | 1.410 | 42 | 4 | 32 | 0 | 0.667 | 0.859 | 1.308 | 1.526 |
| clean | deterministic | True | 0.679 | low | 52 | 30 | 49 | 0.942 | 1.615 | 7 | 13 | 32 | 0 | 0.872 | 1.000 | 1.481 | 1.745 |
| blur2 | deterministic | True | 0.679 | low | 52 | 30 | 46 | 0.885 | 1.538 | 20 | 4 | 28 | 0 | 0.796 | 0.960 | 1.405 | 1.679 |
| clean | deterministic | True | 0.679 | high | 26 | 15 | 24 | 0.923 | 1.692 | 4 | 4 | 18 | 0 | 0.810 | 1.000 | 1.500 | 1.870 |
| blur2 | deterministic | True | 0.679 | high | 26 | 15 | 14 | 0.538 | 1.154 | 22 | 0 | 4 | 0 | 0.343 | 0.733 | 1.034 | 1.316 |
| clean | mc_dropout | False | 0.694 | all | 78 | 45 | 74 | 0.949 | 1.692 | 8 | 16 | 54 | 0 | 0.897 | 0.987 | 1.590 | 1.795 |
| blur2 | mc_dropout | False | 0.694 | all | 78 | 45 | 61 | 0.782 | 1.474 | 38 | 3 | 37 | 0 | 0.692 | 0.872 | 1.359 | 1.590 |
| clean | mc_dropout | False | 0.694 | low | 52 | 30 | 50 | 0.962 | 1.692 | 4 | 12 | 36 | 0 | 0.902 | 1.000 | 1.566 | 1.815 |
| blur2 | mc_dropout | False | 0.694 | low | 52 | 30 | 46 | 0.885 | 1.596 | 18 | 3 | 31 | 0 | 0.796 | 0.960 | 1.460 | 1.729 |
| clean | mc_dropout | False | 0.694 | high | 26 | 15 | 24 | 0.923 | 1.692 | 4 | 4 | 18 | 0 | 0.810 | 1.000 | 1.500 | 1.870 |
| blur2 | mc_dropout | False | 0.694 | high | 26 | 15 | 15 | 0.577 | 1.231 | 20 | 0 | 6 | 0 | 0.375 | 0.778 | 1.080 | 1.409 |

## conformal_differences

| model | density_group | n | malignant | measure | clean | blur2 | difference | lo | hi | difference_shown |
|---|---|---|---|---|---|---|---|---|---|---|
| deterministic | all | 78 | 45 | coverage | 0.936 | 0.769 | -0.167 | -0.269 | -0.064 | True |
| deterministic | all | 78 | 45 | mean_set_size | 1.641 | 1.410 | -0.231 | -0.397 | -0.064 | True |
| deterministic | low | 52 | 30 | coverage | 0.942 | 0.885 | -0.058 | -0.154 | 0.038 | False |
| deterministic | low | 52 | 30 | mean_set_size | 1.615 | 1.538 | -0.077 | -0.283 | 0.132 | False |
| deterministic | high | 26 | 15 | coverage | 0.923 | 0.538 | -0.385 | -0.600 | -0.167 | True |
| deterministic | high | 26 | 15 | mean_set_size | 1.692 | 1.154 | -0.538 | -0.778 | -0.280 | True |
| mc_dropout | all | 78 | 45 | coverage | 0.949 | 0.782 | -0.167 | -0.269 | -0.077 | True |
| mc_dropout | all | 78 | 45 | mean_set_size | 1.692 | 1.474 | -0.218 | -0.372 | -0.064 | True |
| mc_dropout | low | 52 | 30 | coverage | 0.962 | 0.885 | -0.077 | -0.167 | 0.000 | False |
| mc_dropout | low | 52 | 30 | mean_set_size | 1.692 | 1.596 | -0.096 | -0.292 | 0.094 | False |
| mc_dropout | high | 26 | 15 | coverage | 0.923 | 0.577 | -0.346 | -0.565 | -0.125 | True |
| mc_dropout | high | 26 | 15 | mean_set_size | 1.692 | 1.231 | -0.462 | -0.720 | -0.167 | True |

## entropy_correlation

| condition | model_a | model_b | spearman_entropy |
|---|---|---|---|
| clean | mc_dropout | deterministic | 0.988 |
| clean | bayes | deterministic | 0.708 |
| clean | bayes | mc_dropout | 0.700 |
| blur2 | mc_dropout | deterministic | 0.989 |
| blur2 | bayes | deterministic | 0.491 |
| blur2 | bayes | mc_dropout | 0.477 |

## examples

| example | model | key | patient_id | label | density_group | subtlety | p_clean | entropy_clean | decision_clean | review_entropy_20 | cases_with_changed_set | p_blur2 | set_clean | set_blur2 | abs_change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a_error_caught_by_review | deterministic | Mass-Training_P_00065_LEFT_CC_1 | P_00065 | 0 | low | 5 | 0.530 | 0.691 | 1 | 1.000 | nan | nan | nan | nan | nan |
| b_confident_error | deterministic | Mass-Training_P_00134_LEFT_CC_1 | P_00134 | 1 | high | 3 | 0.138 | 0.401 | 0 | 0.000 | nan | nan | nan | nan | nan |
| c_conformal_set_changed | deterministic | Mass-Training_P_00068_RIGHT_CC_1 | P_00068 | 1 | high | 4 | 0.696 | 0.614 | 1 | nan | 51.000 | 0.187 | {malign} | {benign} | 0.509 |
