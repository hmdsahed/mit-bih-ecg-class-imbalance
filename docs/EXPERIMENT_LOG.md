# Experiment log

One line per run. Newest at the bottom. Notebooks are in `notebooks/`, outputs in `results/`. Full audit of runs before 2026-12-07: [AUDIT_2026-12-07.md](AUDIT_2026-12-07.md).

| Date | What ran | Key result | Next step |
|---|---|---|---|
| 2026-11-14 | archive/01 data inspection, ADF/KPSS, rolling variance | ADF rejects unit root 48/48; KPSS rejects stationarity 19/48 | Exploratory only |
| 2026-11-21 | archive/02 model selection + design (RF/XGB/SVM/CNN, subject split) | Subject-independent macro-F1 0.31–0.40; edge-corrected signal best | Freeze protocol |
| 2026-11-22 | archive/03 protocol audit, archive/04 draft, 05 preprocessing v6 | 44 records / 43 subjects / 100,693 beats; 38 features | Baselines |
| 2026-11-22 | 06 LOSO (first two versions, not kept) | Superseded: SVM probabilities broken, threshold seed-dependent | Use 06 (fixed) |
| 2026-11-27 | 06 LOSO, 4 models × 3 seeds (run 6d7cdf0a9f) | Acc 0.93 vs bal-acc 0.49. V-F1 RF 0.874 / XGB 0.852. S-F1 ≤ 0.27. F-F1 ≤ 0.04 | Headroom check |
| 2026-11-27 | 07 headroom (oracle + cross-block selector) | Oracle gain +0.007 V-F1; realistic selector 0.000 | Drop model-selector idea |
| 2026-11-30 | 08 F distribution audit | 208 + 213 = 91.5% of F beats | Audit F on existing preds |
| 2026-11-30 | 09 LOSO F audit | F-AP 0.23–0.51 on 208/213, 0.001–0.002 elsewhere | Within-patient test |
| 2026-11-30 | Experiment 01 class weighting (not kept) | Did not run; design not comparable to 06 | Rerun 06 with `CLASS_WEIGHT_MODE="none"` |
| 2026-12-05 | 10 within-patient 208/213, v3–v7 (not kept) | **Invalid**: loader zeroed all features (AP = prevalence) | Fixed in v8 |
| 2026-12-05 | 11 SFV vs N, within-patient vs other subjects (23 subjects) | AP 0.91–0.97 within vs 0.70–0.89 other subjects | Patient-shift framing |
| 2026-12 | 12 XGB subject-aware weighting ablation | Macro-F1 ≈ unchanged (0.50–0.51); bal-acc 0.53→0.58, F-F1 0.01→0.04. Settings tuned on outer LOSO → exploratory | Paired rerun inside 06 |
| 2026-12-07 | Audit of all past work | 1 critical bug (nb10), preprint tables need regenerating from 06 | Run nb10 v8 |
| 2026-12-07 | 10 within-patient 208/213 **v8** | Same test beats, within vs LOSO: F-AP 0.80–0.93 vs 0.22–0.39; F-F1 0.64–0.91 vs 0.00–0.40; recall at 5 false F/1,000 0.44–0.69 vs 0.03–0.25. Shuffled control 0.08–0.22. Within AP 95% CI lower bounds ≥ 0.735 (episode-cluster bootstrap). LOSO misses F mainly as N. Patient shift confirmed. See `results/2026-12-07_within_patient_208_213_v8/`; its figure is for the manuscript's patient-shift results section | Patient-adaptation experiment (few minutes of the new patient's own beats) |
| 2026-12-07 | 13 patient adaptation, **quick** (8 S/V/F patients, k = 0/25/100, M3_XGB, seed 42) | 06 check passed. Macro-F1 LOSO 0.505 → 0.680 (k = 25) → 0.786 (k = 100) with patient-relative features + k beats ×20; S-F1 0.28 → 0.77; F-F1 0.02 → 0.50; F-AP on 208/213 0.30 → 0.74. ×20 > ×1 at every k. CIs wide (8 patients). See `results/2026-12-07_patient_adaptation_13_quick/` | Full run (43 patients, all k) |
| 2026-12-08 | 13 patient adaptation, **full** (43 patients, k = 0–200, M3_XGB, seed 42) | 06 check passed. Patient-relative features + first k beats ×20: macro-F1 0.505 → 0.638 (k = 25) → 0.742 (k = 100) → 0.778 (k = 200); label-free k = 0 already +0.047 [0.006, 0.097]. S-F1 0.23 → 0.70, V-F1 0.85 → 0.92, F-F1 0.01 → 0.51 (208/213 F-AP 0.30 → 0.78). Ranking norm+×20 > ×20 > ×1 at every k. See `results/2026-12-08_patient_adaptation_13/` | Paper: patient-shift + adaptation results section |
| 2026-12-08 | 14 threshold gap, **full** (4 models, 43 patients, no retraining) | 06 checks passed exactly. M3_XGB one-vs-rest F1 tuned / best single τ / best τ per patient: S 0.20 / 0.26 / 0.60, V 0.85 / 0.87 / 0.93, F 0.03 / 0.03 / 0.42. Best global rule only lifts macro-F1 0.507 → 0.513. S: per-patient AUROC 0.935 vs pooled 0.661 → patient-shift (calibration); split-half per-patient τ S-F1 0.19 → 0.33. F: per-patient AUROC 0.60 → lost separability, τ cannot fix it. See `results/2026-12-08_threshold_gap_14/` | DS1→DS2 split for comparability with published work |
| 2026-12-08 | 15 DS1→DS2 benchmark: notebook added, **not yet run on real data** | Same pipeline as 06 on the de Chazal split (train DS1, test DS2), + patient-relative features, + k-shot adaptation on DS2, + published DS2 table. Tested end to end on synthetic data only | Run quick, then full; paste the printed log line here |
