# Notebook 30: small records, detectable difference, class F, 2026-12-25

No training. All 8 methods give the paper's S-F1, and the tests with all S records equal notebook 29. Planned after the main results were known, so report as sensitivity analyses.

## 1. Only records with enough S beats

| Records | n | Smallest p possible | After Holm: 3 protocol tests / 6 pairs / 10 pairs |
|---|---|---|---|
| all with S beats | 16 | < 0.001 | all < 0.001 |
| 20+ S beats | 8 | 0.008 | 0.023 / 0.047 / 0.078 |
| 20+ without 232 | 7 | 0.016 | 0.047 / 0.094 / 0.16 |
| 30+ S beats | 6 | 0.031 | 0.094 / 0.19 / 0.31 |
| 30+ without 232 | 5 | 0.063 | 0.19 / 0.38 / 0.63 |

* **20+**: Zhang strict is worse than Zhang original on 7 of 7 records that changed (Holm p 0.047, also with the Colab run). Nothing else is significant. Zhang vs CNN is no longer significant (raw p 0.055), but it still points the same way (7 of 8 records).
* **30+**: Zhang strict is worse on 6 of 6 records, but no result can reach 0.05 after Holm with so few records.
* So these subsets support the direction of the Zhang result. They cannot confirm or reject the other comparisons.

## 2. Smallest per-record S-F1 difference found with 80% power

| Comparison | 16 records, one test | 16 records, Holm | 8 records (20+), one test |
|---|---|---|---|
| Strict vs original | 0.11 to 0.23 | 0.13 to 0.23 | 0.14 to 0.23 |
| Between methods (without XGBoost) | 0.14 to 0.30 | 0.20 to 0.47 (10 pairs) | 0.20 to 0.46 |

Mondéjar has the smallest value and Zhang the largest for the protocol. Without record 232 the values are similar. To detect 0.10 between two methods, about 30 to 130 records **with S beats** would be needed; DS2 has 16.

Assumptions: the true difference is the same in every record; records are independent; the spread is the one seen in DS2, made symmetric; two-sided alpha 0.05 (Holm: 0.05 / number of tests, the strictest step). The spread comes from only 16 records, so each value is uncertain by roughly -25% to +55%.

## 3. Class F with and without record 213

Record 213 holds 362 of the 388 F beats (93%). F beats found, and F-F1:

| Method | Full DS2 | Without 213 |
|---|---|---|
| Mondéjar original | 47 of 388, 0.160 | 0 of 26, 0 |
| Mondéjar strict | 27, 0.018 | 1, 0.001 |
| Saenz original | 57, 0.224 | 0, 0 |
| Saenz strict | 8, 0.038 | 0, 0 |
| Zhang original | 0, 0 | 0, 0 |
| Zhang strict | 0, 0 | 0, 0 |
| CNN | 2, 0.007 | 0, 0 |
| XGBoost | 0, 0 | 0, 0 |

Most missed F beats are called N. Mondéjar strict and XGBoost also raise many false F alarms (2,608 and 1,442). Only 26 F beats in 6 records remain without 213, too few to estimate F performance.

## What the paper should say

1. "Restricting the tests to the 8 records with at least 20 S beats left only the protocol effect of Zhang 2021 significant (Holm p = 0.047). With the 6 records with at least 30 S beats, no comparison could reach significance after Holm correction."
2. "With 16 records, the tests could detect a per-record S-F1 difference of about 0.11 to 0.23 between protocols and 0.14 to 0.30 between methods (80% power, single test). A non-significant result is therefore not evidence of equal performance."
3. "Record 213 holds 93% of the DS2 F beats. Without it, no method found more than 1 of the remaining 26, so DS2 cannot be used to compare methods on class F."
