# Notebook 13, full run: patient adaptation (run by HMD, 2026-12-08)

**Full mode**: all 43 LOSO patients, k = 0/10/25/50/100/200, M3_XGB, seed 42. The same test segment for every k (91,663 beats: after each patient's first 200 beats plus a 10-beat gap). The notebook 06 check passed: k = 0 matches 06 within 06's own seed noise (mean |prob diff| 0.008 vs 0.010 seed to seed).

**Main figure:** `13_learning_curve.png`

Best arm: patient-relative features + first k beats, weighted ×20. Pooled over 43 patients, 95% subject-bootstrap CI:

| k (≈ time) | Macro-F1 | S-F1 | V-F1 | F-F1 | F-AP |
|---|---|---|---|---|---|
| LOSO, 0 | 0.505 [0.47, 0.55] | 0.231 | 0.854 | 0.010 | 0.013 |
| 0, no labels (patient-relative features only) | 0.553 [0.49, 0.62] | 0.279 | 0.872 | 0.102 | 0.036 |
| 10 (≈ 8 s) | 0.583 [0.52, 0.64] | 0.343 | 0.878 | 0.148 | 0.067 |
| 25 (≈ 20 s) | 0.638 [0.55, 0.70] | 0.438 | 0.882 | 0.262 | 0.178 |
| 50 (≈ 40 s) | 0.702 [0.57, 0.79] | 0.559 | 0.888 | 0.384 | 0.359 |
| 100 (≈ 1.3 min) | 0.742 [0.59, 0.83] | 0.659 | 0.902 | 0.422 | 0.438 |
| 200 (≈ 2.7 min) | **0.778 [0.61, 0.87]** | **0.695** | **0.917** | **0.514** | **0.565** |

- Paired Δ macro-F1 vs LOSO: +0.047 [0.006, 0.097] with no labels, +0.078 [0.03, 0.12] at k = 10, +0.133 [0.06, 0.19] at k = 25, +0.272 [0.10, 0.37] at k = 200. Every k > 0 is above LOSO for this arm.
- Ranking holds at every k: patient-relative + ×20 > add ×20 > add ×1. Weight ×20 was fixed a priori, not tuned.
- S gains most (0.23 → 0.70). V gains a little (0.85 → 0.92).
- F: on 208 + 213, F-AP 0.30 → 0.78 at k = 200 (within-patient, nb10: 0.80–0.93). F beats called N: 688 → 288 of 769. On the other 41 patients (60 F beats) F is still not detected (AP ≤ 0.01), but false F alarms fall from 55 to 4 per 1,000 non-F beats.
- Subject-level macro-F1 (mean over patients): 0.698 → 0.770.

Limitations: one seed; adapted models reuse the k = 0 temperature and V threshold; F rests on two patients; rr_next is offline; whole-record signal scaling (notebook 05) as in all earlier runs.
