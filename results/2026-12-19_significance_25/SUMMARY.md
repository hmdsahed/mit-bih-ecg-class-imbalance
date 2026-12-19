# Notebook 25, 2026-12-19: per-record results and paired tests (DS2)

Sources: ['nb15 2026-12-08_ds1_ds2_15', 'nb24 2026-12-15_reproduce_strict_24']. Bootstrap 10,000 record resamples, permutation 20,000 sign flips, seed 20261217.
Record 232 holds 1382 of 1837 DS2 S beats; 16 of 22 records have any S beat.

## Pooled S-F1

| Method | S-F1 | without 232 | V-F1 | macro-F1 |
|---|---|---|---|---|
| de Chazal 2004 · original (failed reproduction, not tested) | 0.019 | 0.015 | 0.582 | 0.382 |
| de Chazal 2004 · strict (failed reproduction, not tested) | 0.105 | 0.028 | 0.578 | 0.407 |
| Mondéjar 2019 · original | 0.619 | 0.289 | 0.943 | 0.673 |
| Mondéjar 2019 · strict | 0.551 | 0.189 | 0.871 | 0.593 |
| Saenz-Cogollo 2020 · original | 0.730 | 0.318 | 0.914 | 0.712 |
| Saenz-Cogollo 2020 · strict | 0.642 | 0.204 | 0.818 | 0.617 |
| Zhang 2021 · original | 0.729 | 0.351 | 0.906 | 0.654 |
| Zhang 2021 · strict | 0.633 | 0.083 | 0.868 | 0.620 |
| Ours · XGBoost | 0.204 | 0.294 | 0.926 | 0.519 |

## protocol (strict − original): Δ pooled S-F1 (A − B) [95% bootstrap CI]; Wilcoxon p on per-record S-F1 (Holm); pooled-F1 permutation p (Holm)

| A − B | full DS2 | records A/B better | Wilcoxon p | perm. p | without 232 | Wilcoxon p | perm. p | rests on one record (full / no 232) |
|---|---|---|---|---|---|---|---|---|
| Mondéjar 2019 · strict − Mondéjar 2019 · original | -0.068 [-0.15, +0.00] | 6/10 | 0.148 | 0.431 | -0.100 [-0.18, -0.03] | 0.111 | 0.019 | no / no |
| Saenz-Cogollo 2020 · strict − Saenz-Cogollo 2020 · original | -0.087 [-0.16, -0.02] | 5/6 | 0.638 | 0.163 | -0.114 [-0.18, +0.01] | 0.695 | 0.035 | no / no |
| Zhang 2021 · strict − Zhang 2021 · original | -0.097 [-0.39, -0.00] | 0/10 | 0.006 | 0.523 | -0.268 [-0.41, -0.04] | 0.012 | 0.255 | no / no |

## methods under strict protocol: Δ pooled S-F1 (A − B) [95% bootstrap CI]; Wilcoxon p on per-record S-F1 (Holm); pooled-F1 permutation p (Holm)

| A − B | full DS2 | records A/B better | Wilcoxon p | perm. p | without 232 | Wilcoxon p | perm. p | rests on one record (full / no 232) |
|---|---|---|---|---|---|---|---|---|
| Mondéjar 2019 · strict − Saenz-Cogollo 2020 · strict | -0.091 [-0.15, +0.10] | 12/4 | 0.107 | 1.000 | -0.015 [-0.10, +0.13] | 0.065 | 1.000 | no / yes |
| Mondéjar 2019 · strict − Zhang 2021 · strict | -0.081 [-0.14, +0.17] | 14/2 | 0.046 | 1.000 | +0.106 [+0.01, +0.20] | 0.062 | 0.768 | yes / no |
| Mondéjar 2019 · strict − Ours · XGBoost | +0.348 [-0.21, +0.67] | 7/9 | 0.528 | 1.000 | -0.105 [-0.25, +0.08] | 0.480 | 1.000 | yes / no |
| Saenz-Cogollo 2020 · strict − Zhang 2021 · strict | +0.009 [-0.05, +0.20] | 10/2 | 0.353 | 1.000 | +0.121 [-0.08, +0.24] | 0.480 | 1.000 | yes / no |
| Saenz-Cogollo 2020 · strict − Ours · XGBoost | +0.439 [-0.18, +0.72] | 3/13 | 0.170 | 1.000 | -0.090 [-0.22, +0.03] | 0.062 | 1.000 | yes / no |
| Zhang 2021 · strict − Ours · XGBoost | +0.429 [-0.34, +0.66] | 2/12 | 0.118 | 1.000 | -0.211 [-0.38, +0.02] | 0.021 | 1.000 | yes / no |

## Significant S-F1 differences (Wilcoxon on per-record S-F1, Holm, α = 0.05)

* methods under strict protocol, full DS2: 1 of 6
* methods under strict protocol, without 232: 1 of 6
* protocol (strict − original), full DS2: 1 of 3
* protocol (strict − original), without 232: 1 of 3
