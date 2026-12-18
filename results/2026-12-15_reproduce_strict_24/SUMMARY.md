# Notebook 24, full mode, CPU (4 cores), 2026-12-15

Four published methods, each run under its **original protocol** (should match the paper) and then our **strict protocol**, with the protocol factors switched one at a time. The same 49,691 DS2 beats and AAMI labels are used throughout (except one row scored with Mondéjar's own labels). 95% CI by resampling the 22 DS2 records.

| Method | Reported S Se/+P, S-F1 | Reproduced, original | Strict | S-F1 without 232: original → strict |
|---|---|---|---|---|
| Mondéjar-Guerra 2019, SVM ensemble | 78.1/49.7, 0.607 | **78.0/49.7, 0.607** (exact) | 89.9/39.8, 0.551 [0.13, 0.77] | 0.29 → 0.19 |
| Saenz-Cogollo 2020, random forest | 78.5/68.3, 0.731 | **79.3/67.5, 0.730** (accuracy 0.9614, exact) | 68.0/60.8, 0.642 [0.07, 0.82] | 0.32 → 0.20 |
| Zhang 2021, adversarial CNN | 78.8/90.8, 0.844 | 72.6/73.3, 0.729 (not matched) | 49.3/88.2, 0.633 [0.04, 0.75] | 0.35 → 0.08 |
| de Chazal 2004, LDA | 75.9/38.5, 0.511 | 4.5/1.2, 0.019 (**not reproduced**) | 17.6/7.4, 0.105 | 0.02 → 0.03 |
| Ours, nb23 CNN + causal RR | | | 67.7/40.8, 0.510 [0.10, 0.71] | 0.25 |
| Ours, nb15 XGBoost | | | 19.7/21.1, 0.204 | 0.29 |

Each factor, cumulative (S-F1 on full DS2; without 232 in brackets):

* **Mondéjar**: original 0.607 (0.29). AAMI labels (e, j → N; their code puts e, j in S, so their DS2 has 2,050 S instead of 1,837): 0.635 (0.30). Causal RR: 0.630 (0.28). Ensemble chosen on DS1 (RR + own morphology, not the published 4) instead of the DS2-best of 104: **0.551 (0.19)**.
* **Saenz-Cogollo**: already causal. Number of features chosen on DS1 (k = 3) instead of from the DS2 curve (k = 6): 0.730 → **0.642** (0.32 → 0.20).
* **Zhang**: original 0.729 (0.35). Patient-level validation instead of random beats: 0.735 (0.38), but the seed spread grows (S-F1 0.59 ± 0.25). Causal RR: **0.633 (0.08)**, seeds 0.51 ± 0.32.
* **de Chazal**: our version uses fixed windows instead of ecgpuwave fiducial points. It fails (S Se 4.5%), so we draw no conclusion from it. Without fiducials, LDA leans on each patient's average RR (a patient-identity feature), and that does not transfer.

What this shows:

1. Two public-code methods reproduce **exactly** under their own protocol, so the gap to our models is not a bug in either code base.
2. Under the strict protocol, every reproduced method loses 0.05–0.10 S-F1 on the full DS2 (Mondéjar −0.06, Saenz −0.09, Zhang −0.10 vs our reproduction). The largest single factor is **choosing on DS2** for the feature-engineering methods and **whole-recording RR** for the CNN.
3. Under the strict protocol the published methods still score 0.55–0.64 on full DS2, above our nb23 (0.51). But **without record 232, all of them fall to 0.08–0.20**, below our nb23 (0.25) and XGBoost (0.29). No method, published or ours, gets S-F1 above about 0.3 outside 232.
4. CIs are very wide (for example [0.07, 0.82]) because one record holds 75% of S beats. Differences between methods on full DS2 are not significant.

Also found: Mondéjar's and Saenz-Cogollo's code measure RR between consecutive *annotations*, so rhythm (`+`) and noise (`~`) marks split RR intervals for 1,437 DS2 beats. We kept this because it is part of each method.

Files: `24_all_steps.csv` (every step, with CIs), `24_comparison.csv` + `24_s_f1_reported_original_strict.png` (paper table and figure; grey "reported" dots sit under the blue ones where the reproduction is exact), `24_mondejar_ensembles_DS1.csv`, `24_saenz_k_DS1.csv`, `24_dechazal_configs.csv`, `24_zhang_seeds.csv`.

`24_predictions_DS2.parquet` (added 2026-12-17): every DS2 prediction of every step, one row per beat, for notebook 25. Made by re-running notebook 24 in full mode on the same kind of machine (CPU, 4 cores); all 12 rows of `24_all_steps.csv` came out identical to the run above.
