# Notebook 32: second referee report, 2026-12-25

No neural network was trained. Pooled S-F1 on DS2 and SVDB equals notebooks 24, 27 and 31. All checks were planned after the results were known (exploratory), except the SVDB primary test. The 10-seed test is separate.

## Conclusions that change

1. **SVDB separates more methods because it has more records, not because its S beats are spread out.** The per-record test finds 0.9, 2.6, 4.1 and 5 of 6 pairs with 16, 30, 50 and 73 SVDB records. Making one record hold 75% of the S beats changes none of these numbers: per-record S-F1 gives every record one vote. Concentration harms the **pooled** score instead. With all 73 records and one dominant record, the right method comes first in only 54% of draws (100% without), and one record moves pooled S-F1 by 0.32 (0.04 without). The paper should make these two separate points.
2. **F1 on record 232 says little, but the methods do differ there.** Calling every beat S gives F1 0.874.

| Record 232 | Se | +P | specificity | F1 |
|---|---|---|---|---|
| Mondéjar original / strict | 0.920 / 0.997 | 0.770 / 0.799 | **0.05 / 0.13** | 0.838 / 0.887 |
| Saenz original / strict | 0.898 / 0.801 | 0.989 / 0.995 | 0.96 / 0.99 | 0.941 / 0.888 |
| Zhang original / strict | 0.820 / 0.637 | 0.999 / 0.999 | 1.00 / 1.00 | 0.901 / 0.778 |
| CNN of notebook 23 / 27 | 0.669 / 0.519 | 1.000 / 1.000 | 1.00 / 1.00 | 0.801 / 0.683 |
| XGBoost | 0.036 | 1.000 | 1.00 | 0.070 |
| **every beat S** | 1.000 | 0.776 | 0.00 | 0.874 |

   The report is right about Mondéjar only: it calls 379 (original) and 346 (strict) of the 398 N beats S (the report estimated 382 and 342 of 397). The other methods mislabel at most 14. Replacing a method's answers in record 232 by "every beat S" gives almost the same or a higher pooled S-F1 for all (XGBoost: 0.20 to 0.64).
   INCART P15 is different: "every beat S" gives only 0.457, and Mondéjar (0.886) and the CNN (0.973) clearly beat it.
3. **"DS2 cannot separate the methods" is true for S-F1 only.** The mixed model finds clear differences in how the methods behave, also without Zhang. On DS2, Mondéjar and the CNN find more S beats than Saenz (Holm p 0.007 and 0.019), and Mondéjar raises more false S alarms than Saenz (0.009) and the CNN (0.014).
4. **The strict protocol raises false S alarms** in Mondéjar (odds x 2.9, Holm p 0.001) and Saenz (x 2.8, 0.021). This is the protocol effect that does not depend on Zhang. For Zhang it lowers detection (0.003).
5. **Without Zhang**, no pair differs in per-record S-F1 on full DS2 (Holm p 0.054, 0.054, 0.19) and no protocol effect on it is significant. Without record 232, Mondéjar > Saenz (0.043) and CNN > Saenz (0.037) become significant (exploratory). On SVDB 2 of 3 pairs differ (Mondéjar > Saenz, CNN > Saenz). The sentence "only pairs with Zhang differ" therefore needs "on full DS2, primary test".

## Facts to correct in the text

* **Saenz strict still uses the last 32 beats, not 5 minutes.** Only one factor changed: 6 features to 3. "Every method gets a 5-minute mean" is wrong. The drop 0.730 to 0.642 belongs to the number of features.
* **Next RR interval:** used by Mondéjar and the CNN, and by Saenz only in the **original** version. Its strict version (RR0/average, two QRS widths) does not look ahead. Zhang does not use it.
* **Losing that feature is not the main cause of the drop:** 6 features without it still give 0.718. Without record 232 it matters more: adding it to the 3 strict features gives 0.280 instead of 0.204.
* **Leads:** MLII (Saenz: channel 0, which is V5 in training record 114), lead II on INCART, ECG1 on SVDB. V1 is in the converted INCART files, but none of the tested models reads it. Remove "and V1 as the second lead".
* **49,691 beats:** 49,705 annotated N/S/V/F beats minus 14 too close to a record edge. With the 7 Q beats the total is 49,712, one more than the 49,711 the report quotes; we did not find where that one beat differs.
* **SVDB was aligned** as INCART: one shift per record (median 6 samples at 360 Hz, range -14 to 12, 76 of 78 records).
* **"0.7 of 6 pairs with 16 SVDB records"** came from an approximate p-value. The exact test gives 0.9.

## One primary analysis (proposal)

Per-record S-F1, all records with S beats, Wilcoxon, the 6 pairs of the 4 strict models, Holm over 6. The 3 protocol comparisons are their own family. Everything else is exploratory; XGBoost goes to a supplement.

| Primary test, Holm p | DS2, CNN of nb23 | DS2, CNN of nb27 | SVDB |
|---|---|---|---|
| Mondéjar vs Zhang | **0.038** | **0.038** | **< 0.001** |
| Zhang vs CNN | **0.014** | **0.018** | **< 0.001** |
| Mondéjar vs Saenz | 0.072 | 0.086 | **< 0.001** |
| Saenz vs CNN | 0.072 | 0.086 | **0.002** |
| Saenz vs Zhang | 0.35 | 0.35 | **0.027** |
| Mondéjar vs CNN | 0.35 | 0.35 | 0.74 |

So it is 2 of 6 on DS2 and 5 of 6 on SVDB, with either CNN. With this family DS2 can detect a difference of 0.19 to 0.43 (80% power, first Holm step), SVDB 0.10 to 0.17. The report's 0.20 to 0.47 was for 10 pairs.

## V-F1 and macro-F1, same 6 pairs (exploratory)

Wilcoxon per record, Holm over 6 within each metric and record set. Raw p for the pairs without a CNN equal notebook 25. Holm p:

| Pair | V-F1, full / no 232 | macro-F1, full / no 232 |
|---|---|---|
| **CNN of notebook 23** | | |
| Mondéjar vs Saenz | 0.25 / 0.25 | 0.59 / 0.27 |
| Mondéjar vs Zhang | 1.00 / 1.00 | 1.00 / 1.00 |
| Mondéjar vs CNN | 1.00 / 1.00 | 1.00 / 1.00 |
| Saenz vs Zhang | 0.47 / 0.47 | 1.00 / 1.00 |
| Saenz vs CNN | 0.54 / 0.54 | 0.12 / 0.17 |
| Zhang vs CNN | 1.00 / 1.00 | 0.41 / 0.49 |
| **CNN of notebook 27** (other pairs as above) | | |
| Mondéjar vs CNN | 1.00 / 1.00 | 1.00 / 1.00 |
| Saenz vs CNN | 0.48 / 0.48 | **0.045** / 0.055 |
| Zhang vs CNN | 1.00 / 1.00 | 0.18 / 0.27 |

* With the CNN of notebook 23, no pair differs in V-F1 or macro-F1.
* With the CNN of notebook 27, one pair does: its macro-F1 is higher than Saenz's on 18 of 22 records, although its pooled macro-F1 is lower (0.568 against 0.617). Without record 232 it is just not significant. So this result depends on the training run.
* Pooled differences, CIs and record counts: `32_V_and_macro_F1.csv`.

## Mixed model

Logistic model with a random effect per record and method (`src/glmm.py`), for detection (records with S beats) and false alarms (all records, also those without S beats). The p-values were checked by swapping the methods within records. All conclusions above hold with both p-values; for pairs with Zhang the model's p-value is somewhat too small.

## Limits

* Zhang is notebook 24's run, whose seed 123 collapsed. The seed test may change every pair that includes it.
* The dominant SVDB record was made by counting a real record's beats many times. Real SVDB sets of 16 with one record above 50% almost all contain record 865 (98%), so they cannot test the pooled ranking fairly. They find a similar number of pairs (0.8 against 1.1).
* SVDB also differs from DS2 in population, lead and sampling rate; this notebook does not separate those.
