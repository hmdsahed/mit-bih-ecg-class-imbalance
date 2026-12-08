# Notebook 15, full run: DS1→DS2 benchmark (run by HMD, 2026-12-08)

**Full mode**: 4 models × 3 seeds, de Chazal split (train 22 DS1 records, test 22 DS2 records), k = 0/25/50/100/200 adaptation with M3_XGB. Class-count check passed: DS2 N 44,246 / S 1,837 / V 3,220 / F 388, which is within 13 beats of the published counts.

**Benchmark (M3_XGB, raw features, 3-seed average, all 49,691 DS2 beats, 95% record-bootstrap CI)**

| Macro-F1 | Accuracy | S Se / +P / F1 | V Se / +P / F1 | F Se / +P / F1 |
|---|---|---|---|---|
| 0.519 [0.47, 0.58] | 0.901 | 19.7 / 21.1 / 0.204 | 87.4 / 98.6 / 0.926 | 0 / 0 / 0.000 |

- **Seeds and record 202 make little difference**: macro-F1 ranges only 0.518–0.520 across seeds, and 0.516 without record 202.
- **DS1→DS2 ≈ LOSO on the same beats**: the notebook 06 LOSO models score macro-F1 0.531 (S 0.243, V 0.924, F 0.019) on these DS2 beats. The split is not what keeps F1 low.
- **This matches the closest prior work**: S-F1 0.204 vs 0.199 in Alforja & Aban 2026 (XGBoost). Their macro-F1 is 0.580, mostly because of F (0.197 vs our 0.000).
- **Other models**: RF 0.515, LogReg 0.486, XGB morphology-only 0.454.
- **Patient-relative features without labels do not help here** (M3_XGB 0.506, Δ −0.013 [−0.043, +0.017]; LogReg falls to 0.391). Under LOSO they gave +0.047, so the label-free gain does not carry over to this split.
- **Where errors fall**: N→F false alarms 1,392 (most in 214, 117, 210, 202) and N→S 1,245. 385 of the 388 F beats are called N.

**Adaptation on DS2** (norm_add_w20, seed 42, 45,071 beats after each record's first 210)

| k | Macro-F1 | S-F1 | S-AP | V-F1 | F-F1 | F-AP |
|---|---|---|---|---|---|---|
| 0, raw | 0.520 | 0.213 | 0.162 | 0.924 | 0.000 | 0.016 |
| 0, patient-relative | 0.508 | 0.179 | 0.108 | 0.893 | 0.000 | 0.099 |
| 25 | 0.561 | 0.377 | 0.389 | 0.900 | 0.000 | 0.129 |
| 100 | 0.640 | 0.675 | 0.830 | 0.906 | 0.000 | 0.173 |
| 200 | **0.654** | **0.714** | **0.880** | 0.911 | 0.010 | 0.261 |

- **S is the clear gain**: S-AP rises from 0.16 to 0.88 and S-F1 from 0.21 to 0.71, similar to notebook 13 (S-F1 0.70).
- **The paired Δ macro-F1 CI includes 0** at every k ([−0.028, +0.226] at k = 200). DS2 has 22 records and S is concentrated in record 232, so the bootstrap is very wide. Report it as a large point gain with wide uncertainty.
- **F is not fixed on DS2** (F-F1 ≈ 0, F-AP only 0.26), unlike notebook 13 (F-F1 0.51). F on DS2 is almost entirely record 213 (362 of 388 beats).

Limitations: one fixed split; S rests mostly on 232 and F on 213; adaptation uses one seed and reuses the k = 0 T and τ; rr_next is offline.
