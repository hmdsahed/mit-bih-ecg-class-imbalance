# Notebook 26, full mode, CPU (4 cores), 2026-12-18

External check on INCART (32 patients, 175,859 beats, S 1,959). Every model was trained on MIT-BIH DS1 only, with the strict choices from notebooks 23/24, and tested on INCART **without retraining**. 95% CI by resampling the 32 patients.

| Model | DS2 S-F1 (this run) | DS2 without 232 | INCART S Se/+P | **INCART S-F1** [95% CI] | INCART without P15 | INCART V-F1 | INCART macro-F1 |
|---|---|---|---|---|---|---|---|
| Ours, CNN + causal RR | 0.47 (nb23: 0.51) | 0.27 | 81.0/29.7 | **0.44** [0.06, 0.69] | 0.20 | 0.86 | 0.61 |
| Mondéjar-Guerra 2019, strict | 0.55 (exact) | 0.19 | 79.0/11.6 | **0.20** [0.02, 0.41] | 0.10 | 0.80 | 0.49 |
| Saenz-Cogollo 2020, strict | 0.64 (exact) | 0.20 | 22.0/19.7 | **0.21** [0.02, 0.44] | 0.27 | 0.85 | 0.51 |
| Zhang 2021, strict | 0.63 (exact) | 0.08 | 6.5/16.3 | **0.09** [0.02, 0.15] | 0.04 | 0.88 | 0.53 |

What this shows:

1. **The published methods do not transfer.** Strict S-F1 drops from 0.55–0.64 on DS2 to 0.09–0.21 on INCART. Our CNN holds (0.47 → 0.44) and ranks first, but its CI is wide.
2. **INCART has its own "record 232".** Patient P15 (records I33, I34) holds 57% of INCART S beats. Removing P15 changes S-F1 by −0.23 (ours), −0.11 (Mondéjar), −0.06 (Zhang); removing any other patient changes it by at most 0.02–0.05. For Saenz-Cogollo the largest change comes from P10 (21% of S, −0.12). So pooled S-F1 on INCART is again decided by one or two patients.
3. **Outside the dominant patient, everything is low.** INCART without P15: 0.04–0.27; DS2 without 232: 0.08–0.27. Same range on two databases, which supports the paper's main claim: the paradox is general, not a quirk of record 232.

Checks:
* INCART counts (N 153,674, S 1,959, V 20,007, F 219) and the per-record R shifts (75/75) equal notebook 18.
* Mondéjar, Saenz-Cogollo and Zhang strict reproduce nb24's DS2 S-F1 exactly (0.551, 0.642, 0.633), so these are the same models.
* Our CNN does not retrain bit-for-bit like nb23 on this machine (different early-stopping epochs; same result with torch 2.14.1 and 2.16). DS2 0.47 here vs 0.51 in nb23, within its seed spread (per seed: DS2 0.42 / 0.62 / 0.44, INCART 0.43 / 0.40 / 0.45, `26_seeds.csv`). Report the INCART value with this run's DS2 value. Zhang's seeds vary much more on INCART (0.06–0.19).
* Saenz-Cogollo: their 96-sample window does not fit a few INCART beats at a record's very end; those beats are skipped (coverage still 1.000 after rounding). Never happens in MIT-BIH.

Files: `26_incart_table.csv` (paper table), `26_incart_leave_one_patient_out.png/.pdf` (paper figure, same layout as manuscript Fig. 3), `26_leave_one_patient_out_S_F1.csv`, `26_leave_one_patient_out_summary.csv`, `26_leave_one_record_out_S_F1.csv`, `26_incart_patients.csv`, `26_seeds.csv`, `26_all_scores.csv`, `26_predictions_INCART.parquet` (per beat), `26_run_summary.json`.
