# Notebook 40: the RR rule against all methods, with Alforja & Aban 2026, 2026-12-27

**Exploratory.** Same tests as notebook 37, now with Alforja & Aban 2026 in the family. The 20 tests of notebook 37 come back exactly before correction.

## Result (rule with t = 0.81; test over records or patients and seeds)

Difference in mean per-record S-F1, method minus rule. Holm 5 = the five published methods; Holm 6 = these and our CNN.

| Method | DS2 | Holm 5 | SVDB | Holm 5 | INCART | Holm 5 |
|---|---|---|---|---|---|---|
| Wang 2020 | +0.03 | 1.00 | -0.28 | **< 0.001** | 0.00 | 0.97 |
| Mondéjar-Guerra 2019 | +0.01 | 1.00 | -0.14 | **< 0.001** | -0.02 | 0.89 |
| Saenz-Cogollo 2020 | -0.09 | 0.69 | -0.33 | **< 0.001** | -0.08 | 0.69 |
| Zhang-style | -0.08 | 1.00 | -0.32 | **< 0.001** | -0.09 | 0.89 |
| **Alforja & Aban 2026** | +0.11 | 1.00 | -0.07 | 0.11 | +0.17 | **0.043** |

* **The two uncorrected tests in draft v21 are right** (p 0.11 and 0.009; DS2 p 0.44).
* **After correction the conclusions stay:** not different on DS2, the rule beats four of the five on SVDB, and Alforja & Aban beats the rule on INCART.
* **The INCART result is borderline.** Holm p is 0.043 over five methods and 0.051 with our CNN as a sixth. Leaving out one patient, it stays below 0.05 (p times 5) in only 10 of 19 cases. The Wilcoxon test is clearer (15 of 19 patients, Holm p 0.003).
* On SVDB the Wilcoxon test agrees (p 0.094).
* **Planned rule, t = 0.51:** Alforja & Aban beats it on SVDB (Holm p < 0.001) and INCART (0.006), not on DS2 (0.13).
* On SVDB every t from 0.76 to 0.90 scores above every method (best 0.454). At 0.74 and 0.92 it does not.
* On INCART the rule raises a median of 452 false S alarms per hour, against 13 for Alforja & Aban.

## Corrections for draft v21

1. **Supplement, table of the RR rule, row "Best of five methods":** these are the old five, with our CNN. For the five published methods: DS2 0.39 (0.68), without record 232 0.42 (0.39), SVDB 0.45 (0.45), INCART 0.37 (0.48).
2. **Supplement, CNN results:** "the highest of all trained models on DS2 (0.41) and SVDB (0.40); only the RR rule scored higher on SVDB" is no longer true. Alforja & Aban has 0.45 on SVDB. The CNN is highest on DS2 only (0.41 against 0.39).
3. **Main text, RR-rule paragraph:** SVDB Holm p is < 0.001 for the four methods (0.002 belonged to our CNN); INCART Holm p = 0.043; remove "uncorrected". Holm p ≥ 0.69 on DS2 now holds for all five.
4. **Supplement, RR rule against Alforja & Aban:** replace "uncorrected" by the Holm values, and give the borderline note.
5. **Limitations:** the threshold 0.81 was added after the results of the *methods* were known, but before any test score of the *rule*. The present sentence can be read as the second.

All other RR-rule sentences match, including the abstract and the contributions.

## Two further checks (added after a review of draft v22)

**S-F1 at a fixed 3.7% prevalence, without record 232:** Alforja & Aban **0.61**, our CNN 0.54, Wang 0.46, Mondéjar-Guerra 0.43, Saenz-Cogollo 0.36, Zhang-style 0.35. Alforja & Aban is the only method whose S-F1 rises without record 232 (0.20 to 0.39). Prevalence alone would have lowered it to 0.12, but its sensitivity rises from 16% to 61%, with the same false-positive rate (1.5%).

**Protocol effect on SVDB** exists for two methods, not one: Zhang-style (planned; -0.03 [-0.08, 0.03], p 0.34) and Saenz-Cogollo (exploratory, 20 forest seeds; -0.01 [-0.04, 0.02], p 0.60). Neither is significant. The original-protocol versions of Mondéjar-Guerra and Wang were not run on SVDB. The sentence "covers only the Zhang-style model" in the limitations must change.
