# Notebook 44: would another DS1/DS2 split crown another method? 2026-12-29

**Exploratory, added after all other results were known.** Plan `docs/PLAN_44_other_splits.md` (commit 9baca10) before any new split was run; analysis code (bd0c31e) before any score was seen. Section "Checks" was added after the results.

The four exact reproductions (strict protocol) were retrained on 25 random patient-disjoint cuts of the 44 records into 22 + 22, each used in both directions: 50 runs, 200 trainings. Record 232 is tested in 25 of the 50. Check: on DS1 to DS2 the code gives the known strict scores.

## Answer: yes, with pooled S-F1. Much less with per-record S-F1

| First place, % of 50 runs | Pooled S-F1 | Mean per-record S-F1 |
|---|---|---|
| Mondéjar-Guerra 2019 | 38 | 4 |
| Wang 2020 | 36 | 4 |
| Alforja & Aban 2026 | 26 | **92** |
| Saenz-Cogollo 2020 | 0 (16 to 38 in the checks) | 0 |

* The planned rule was: "the split decides the winner" if no method is first in 80% of runs. **Pooled: it does (highest 38%). Per record: it does not (92%).**
* On standard DS1/DS2 the pooled winner is Wang 2020, and Alforja & Aban is last.

| Pooled S-F1 | Standard DS2 | Mean over 50 runs | Middle 95% of runs |
|---|---|---|---|
| Wang | 0.69 | 0.36 | 0.16 to 0.73 |
| Mondéjar-Guerra | 0.55 | 0.35 | 0.10 to 0.58 |
| Saenz-Cogollo | 0.63 | 0.10 (0.27 to 0.40 in the checks) | 0.00 to 0.40 |
| Alforja & Aban | 0.20 | 0.23 | 0.09 to 0.44 |

* **One unchanged method (Wang) covers most of the published range (0.20 to 0.84)** just by changing which patients are tested. The training seed moves it far less: SD 0.02 over 20 seeds on DS2, against 0.19 over splits.
* Where record 232 lands explains much of this: Wang averages 0.50 when it is tested and 0.23 when it is in training.
* The order of the methods agrees better between splits per record (Kendall's tau 0.71) than pooled (0.36).
* **Published gaps:** 70 of the 78 differences between the 13 published S-F1 values in table 1 are smaller than 1.96 SD of what the split alone does to a difference between two of our methods (0.37). With only the 25 runs that test record 232: 64 of 78. With our most stable pair as the yardstick: 53 of 78, or 40 of 78 with 232 tested. This assumes that published methods differ from each other about as ours do.

## Checks added after the results

* **Saenz-Cogollo's fall to 0.10 is mostly our rule, not the method.** Its 3 features are ranked again on each training half, and often no rhythm feature is chosen. With the DS1 features kept it averages 0.40; with 6 features 0.27 (ranked again) or 0.37. Do not quote 0.10 as its performance.
* **The main result holds in every variant:** pooled, no method is first in more than 38% of runs; per record, Alforja & Aban is first in 92%.
* The tau of 0.36 is raised by Saenz-Cogollo's low place. In the other variants pooled tau is 0.04 to 0.13 and per-record tau 0.60 to 0.62.
* **More records did not clearly give more power.** Repeated cross-validation (32 records with S beats) separates 4 of 6 pairs as planned, but only 1 or 2 in the other Saenz variants. Report it as unclear, not as proof of recommendation 7.

## Limits

* Runs share the same 44 records, so 92% is not a confidence level, and no p-values are given over runs.
* Settings (number of features, loss, SVM parts, alpha) were chosen on DS1 and not chosen again; DS1 records are in the test halves.
* One training seed per run.
* Alforja & Aban first per record agrees with SVDB, but it still finds few S beats in record 232.

## Is it new?

Gorman and Bedrick 2019 (doi 10.18653/v1/P19-1267) did this for part-of-speech taggers: some published rankings did not survive random splits. We found no paper that did it for MIT-BIH beat classification. Closest: Di Paolo and Garcez Castro 2024 changed the split but reported no comparison with the original one; Merdjanovska and Rashkovska 2023 used patient-grouped cross-validation but reported fold averages. A search cannot prove that nothing exists.
