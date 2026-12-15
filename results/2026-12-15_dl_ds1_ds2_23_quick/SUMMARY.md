# Notebook 23, quick mode (1 seed, 4 runs), CPU, 2026-12-15

DS1→DS2, 4-fold CV by record inside DS1 for early stopping and the S threshold. DS2 used once. Seed 42 only, so treat as a first look; the full run (3 seeds + adversarial) is still to do.

| Run (argmax rule) | S Se | S +P | S-F1 [95% CI, by record] | S-F1 without 232 | V-F1 | macro-F1 |
|---|---|---|---|---|---|---|
| XGBoost, nb15 (reference) | 19.7 | 21.1 | 0.20 | 0.29 | 0.93 | 0.52 |
| cnn_only (no RR) | 47.9 | 46.5 | 0.47 [0.09, 0.60] | 0.21 | 0.84 | 0.57 |
| rr_only_global (no CNN) | 8.5 | 17.5 | 0.11 [0.00, 0.18] | 0.05 | 0.62 | 0.42 |
| **cnn_rr_global (primary)** | 87.0 | 50.0 | **0.64 [0.13, 0.86]** | 0.27 | 0.88 | 0.63 |
| cnn_rr_causal (deployable) | 52.4 | 35.4 | 0.42 [0.14, 0.57] | 0.26 | 0.80 | 0.55 |

Primary with the DS1-tuned S threshold (τ = 0.62): S 66.7 / 65.1, S-F1 0.66 [0.18, 0.78], without 232 0.38, V-F1 0.82.

**Read this before using the numbers.**
* Most of the S gain is record 232 (1,382 of 1,837 DS2 S beats). Without 232 all models sit at S-F1 0.21–0.38, close to XGBoost (0.29).
* `global` RR (mean over the whole test recording, as Zhang 2021 / Niu 2020) beats `causal` (trailing 5 min) on DS2. But DS1 out-of-fold macro-F1 ranks causal higher (0.565 vs 0.532), so a DS1-only choice would have picked causal. Report both.
* The DS1-tuned S threshold is unstable (cnn_only: S-F1 0.47 → 0.03, cnn_rr_causal 0.42 → 0.26). Argmax is the safer primary rule.
* RR alone is weak: RR ratios do not separate S from V. The CNN morphology is needed.

Files: `23_ds2_metrics.csv`, `23_ds1_oof_ranking.csv`, `23_bootstrap_ci.csv`, `23_per_record_S_primary.csv`, `23_published_comparison.csv`, `23_s_f1_vs_published.png`, `23_run_summary.json`.
