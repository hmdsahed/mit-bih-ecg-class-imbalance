# Notebook 23, full mode (5 runs × 3 seeds × 4 DS1 folds), Colab GPU, 2026-12-15

Argmax rule (primary; the DS1-tuned S threshold did not transfer). Seed ensemble, 95% CI by resampling DS2 records.

| Run | S Se | S +P | S-F1 [95% CI] (full DS2, compare with papers) | S-F1 without 232 (validation only) | V-F1 | macro-F1 | DS1 OOF macro-F1 |
|---|---|---|---|---|---|---|---|
| XGBoost, nb15 | 19.7 | 21.1 | 0.20 | 0.29 | 0.93 | 0.52 | |
| **cnn_rr_global (pre-declared primary)** | 85.7 | 51.0 | **0.64 [0.12, 0.88]** | 0.27 | 0.89 | 0.62 | 0.536 |
| cnn_rr_adv_global | 83.3 | 48.6 | 0.61 [0.15, 0.85] | 0.29 | 0.90 | 0.62 | 0.537 |
| cnn_rr_causal (deployable) | 67.7 | 40.8 | 0.51 [0.10, 0.71] | 0.25 | 0.83 | 0.58 | **0.576** |
| rr_only_global | 23.7 | 31.3 | 0.27 [0.02, 0.42] | 0.06 | 0.64 | 0.47 | 0.475 |
| cnn_only | 12.4 | 18.7 | 0.15 [0.06, 0.26] | 0.17 | 0.80 | 0.48 | 0.458 |

* The whole S gain sits in record 232 (1,382 of 1,837 DS2 S beats). Without 232 no model beats XGBoost (0.29).
* A DS1-only choice picks `cnn_rr_causal` (0.51). `global` RR (whole test recording, as Zhang 2021 / Niu 2020) adds 0.13 on DS2.
* CNN + RR is needed: neither branch alone works. The quick run's cnn_only 0.47 (1 seed) did not hold up (3 seeds: 0.15).
* Adversarial patient head: no gain (0.61 vs 0.64).
* Seed spread is large (cnn_rr_causal seed 2026: S-F1 0.25 vs 0.51–0.56 for the others). Always report the ensemble and per-seed numbers.
* F-F1 ≈ 0 for every run.

**Tables for the paper.** `23_published_comparison.csv` + `23_s_f1_vs_published.png` = published rows + XGBoost + cnn_rr_global (primary) + cnn_rr_causal (deployable), full DS2. `23_ablation.csv` = all five runs (both rules) for the ablation table.
