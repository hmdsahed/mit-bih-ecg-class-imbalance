# Notebook 31: external test on SVDB, 2026-12-25

78 records, 184,388 scored beats, S 12,195. Four strict models trained on MIT-BIH DS1, no retraining, no tuning. The test plan was committed before any model was run on SVDB (commit `8505230`).

**Main result: with S beats from many patients, the methods can be told apart.** The same test finds 5 of 6 pairs different on SVDB and 2 of 6 on DS2.

| Model | DS2 S-F1 | SVDB S Se/+P | **SVDB S-F1** [95% CI] | largest change from one record, DS2 / SVDB | median per-record S-F1, DS2 / SVDB |
|---|---|---|---|---|---|
| Mondéjar-Guerra 2019 strict | 0.55 | 50.4/41.2 | **0.45** [0.35, 0.54] | 0.36 / 0.03 | 0.21 / 0.35 |
| Ours, CNN + causal RR | 0.47 | 23.7/52.1 | **0.33** [0.23, 0.44] | 0.20 / 0.04 | 0.38 / 0.30 |
| Saenz-Cogollo 2020 strict | 0.64 | 12.9/50.8 | **0.21** [0.13, 0.29] | 0.44 / 0.03 | 0.12 / 0.12 |
| Zhang 2021 strict | 0.63 | 8.6/51.7 | **0.15** [0.08, 0.24] | 0.55 / 0.02 | 0.00 / 0.00 |

| Primary test: per-record S-F1, 73 records | typical difference | Holm p | same result in all 7 checks? |
|---|---|---|---|
| CNN > Zhang | 0.20 | < 0.001 | yes |
| Mondéjar > Saenz | 0.17 | < 0.001 | yes |
| CNN > Saenz | 0.13 | 0.002 | yes |
| Mondéjar > Zhang | 0.24 | < 0.001 | no: 0.088 with Zhang seed 2026 alone |
| Saenz > Zhang | 0.06 | 0.027 | no: 0.68 and 1.0 with seeds 42 and 2026 alone |
| CNN vs Mondéjar | 0.01 | 0.74 | never significant |

* **S beats are spread out.** The largest record (865) holds 15% (232 in DS2: 75%; P15 in INCART: 57%).
* **Sample size.** Random sets of 16 SVDB records find on average 0.7 of the 6 pairs, sets of 30 find 2.5.
* **The pooled order turns around** (not in the plan): Saenz and Zhang are first on DS2, last on SVDB. The per-record medians of DS2 already put them last.
* **False S alarms per hour (median, 78 records):** Mondéjar 110, Saenz 17, CNN 4, Zhang 0. Mondéjar finds the most S beats but raises by far the most false alarms.
* **PR-AUC per record (median):** CNN 0.80, Zhang 0.80, Mondéjar 0.42, Saenz 0.33. CNN and Zhang rank S beats well inside a record but miss most of them at their fixed threshold.

## Limits

* Sampling rate is not the cause of the low scores: DS2 reduced to 128 Hz changes S-F1 by at most 0.008.
* The leads are called only ECG1 and ECG2. ECG1 replaced MLII; its QRS is upright in 57 of 78 records. With only the upright records the conclusions stay.
* SVDB gives no patient IDs. Two record pairs look alike (827/873, 829/877); dropping one of each changes nothing important.
* Zhang here is notebook 27's run (DS2 0.633), not the Colab run (0.736).
* The CNN is the retrained one of notebook 27 (DS2 0.469, the paper's DS2 value is 0.510).
* Only the strict models were tested, so SVDB says nothing about original vs strict protocol.

## Suggested sentences for the paper

1. Results: "On SVDB, where 73 of 78 records contain S beats and the largest holds 15% of them, removing any single record changed pooled S-F1 by at most 0.04. The same record-level test that separated 2 of 6 method pairs on DS2 separated 5 of 6 on SVDB, three of them in every sensitivity check."
2. Discussion: "The pooled ranking on DS2 did not carry over: the two methods with the highest pooled S-F1 on DS2 were the two lowest on SVDB."
3. Limitation: "SVDB is sampled at 128 Hz with unspecified leads. Reducing DS2 to 128 Hz changed S-F1 by at most 0.008, so the lower scores are not explained by the sampling rate; lead differences cannot be excluded."

Files: `31_svdb.pdf/.png` (paper figure), `31_predictions.parquet` (per beat), `31_primary_tests.csv`, `31_pooled.csv`, `31_sensitivity.csv`, and one CSV per other table.
