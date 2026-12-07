# Notebook 13, quick run: patient adaptation (run by HMD, 2026-12-07)

**Quick mode**: 8 patients chosen because they carry S/V/F (208, 213, 201_202, 232, 209, 222, 119, 233), k = 0/25/100, M3_XGB, seed 42. Same test segment for every k (20,951 beats, 723 F). The notebook 06 check passed (k = 0 matches 06 within its seed noise; otherwise the notebook stops before saving). Not a paper result yet: needs the full 43-patient run.

| Arm | k | Macro-F1 [95% CI] | S-F1 | F-F1 | F-AP |
|---|---|---|---|---|---|
| LOSO (06 setting) | 0 | 0.505 [0.44, 0.57] | 0.280 | 0.019 | 0.057 |
| Patient-relative features | 0 | 0.570 [0.47, 0.67] | 0.316 | 0.177 | 0.110 |
| Add k beats ×1 | 100 | 0.632 [0.51, 0.75] | 0.621 | 0.140 | 0.098 |
| Add k beats ×20 | 25 | 0.617 [0.51, 0.70] | 0.526 | 0.163 | 0.134 |
| Add k beats ×20 | 100 | 0.729 [0.55, 0.84] | 0.730 | 0.343 | 0.319 |
| Patient-relative + k ×20 | 25 | 0.680 [0.54, 0.77] | 0.528 | 0.356 | 0.351 |
| Patient-relative + k ×20 | 100 | **0.786 [0.60, 0.90]** | **0.765** | **0.505** | **0.570** |

- Paired Δ vs LOSO (subject bootstrap): macro-F1 +0.18 [0.08, 0.26] at k = 25 and +0.28 [0.11, 0.42] at k = 100 (patient-relative arm). S-F1 +0.49 [0.03, 0.78] at k = 100. V-F1 barely changes (0.89 → 0.92).
- Upweighting matters: ×20 beats ×1 at every k.
- F (208 + 213): F-AP 0.30 → 0.74 at k = 100 (within-patient in nb10: 0.80–0.93). F beats called N: 655 → 334 of 723.
- Other patients: false F alarms per 1,000 non-F fall from 109 (LOSO) to about 15.
- CIs are wide (8 patients). One seed. Reused k = 0 temperature/V threshold.
