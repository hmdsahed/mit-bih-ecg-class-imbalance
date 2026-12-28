# Notebook 42: the next RR interval on and off, 2026-12-27

**Exploratory** (review comment major 6). Plan `docs/PLAN_42_next_rr.md`, committed before training. Trained on DS1, 20 seeds per method (Mondéjar-Guerra has none). All retrained published models gave exactly the saved decisions (every seed of Zhang-style and Saenz-Cogollo; seed 1 of Wang and Alforja & Aban; Mondéjar-Guerra).

## Answer

**The next RR helps a little, but it does not explain the order of the methods.** Alforja & Aban stays first per record in all three databases, with and without it. On SVDB the same 4 of 6 primary pairs are separated in every setting, and on DS2 0 of 6.

| Mean per-record S-F1, without → with | DS2 | SVDB | INCART (per patient) |
|---|---|---|---|
| Alforja & Aban (published: with) | 0.38 → 0.39 | 0.41 → 0.45 **(+0.05, p 0.001)** | 0.30 → 0.37 |
| Wang (with) | 0.28 → 0.32 | 0.23 → 0.25 | 0.18 → 0.20 |
| Mondéjar-Guerra (with) | 0.27 → 0.30 | 0.36 → 0.39 **(+0.03, p 0.037)** | 0.18 → 0.18 |
| Saenz-Cogollo (without) | 0.19 → 0.28 | 0.19 → 0.26 **(+0.07, p 0.002)** | 0.13 → 0.21 |
| Zhang-style (without) | 0.20 → 0.22 | 0.20 → 0.23 | 0.19 → 0.26 |

Bold: Holm p < 0.05 over the five methods. No effect on DS2 or INCART is significant, but almost all point the same way.

## Lead of Alforja & Aban at equal information (S-F1)

| Lead over | SVDB: published | All with | All without |
|---|---|---|---|
| Wang | 0.21 | 0.21 | 0.18 |
| Mondéjar-Guerra (not significant) | 0.07 | 0.07 | 0.05 |
| Saenz-Cogollo | 0.26 | 0.20 | 0.22 |
| Zhang-style | 0.25 | 0.23 | 0.21 |

**INCART is less stable:** separated primary pairs are 3 of 6 as published, 2 all with, 0 all without. The order still starts with Alforja & Aban, but its lead there is not significant without the next RR.

By the rule in the plan (the lead must halve), the next RR explains **none** of the 12 leads by S-F1, and 2 of 12 by PR-AUC: over Wang on DS2 (0.14 to 0.03) and over Zhang-style on INCART (0.11 to 0.03 with, 0.04 without). None of these two leads was significant.

## Without a threshold (PR-AUC per record)

* Alforja & Aban stays first everywhere, but on DS2 it falls from 0.69 to 0.56 without the next RR, close to Wang (0.52) and Zhang-style (0.51).
* **"PR-AUC separates 2 of 6 pairs on DS2" (notebook 41) is fragile:** 0 of 6 at equal information, with or without the next RR. Do not build a claim on it.
* SVDB: 6 of 6 published, 5 of 6 all with, 6 of 6 all without.

## RR rule on equal information

The rule never sees the next beat. On SVDB, against the methods **without** the next RR, it is above **all five** by S-F1 with their own decision, also above Alforja & Aban (0.52 against 0.41, Holm p 0.005). By PR-AUC Alforja & Aban stays above the rule (0.65 against 0.54, p 0.008). Thresholds were not tuned for these new versions, and tuning helped Alforja & Aban before, so this is not a new headline.

## Record 232 again

For Zhang-style, adding the next RR **lowers** pooled S-F1 on DS2 (0.41 to 0.30). Without record 232 it **raises** it (0.23 to 0.28), as on SVDB (0.19 to 0.21) and INCART (0.33 to 0.47). The pooled fall comes from fewer S beats found in 232 (43% to 23%). A good example for the paper: with pooled S-F1 one would have dropped a useful input. Alforja & Aban finds about 1% of the S beats of 232 in both versions.

## Two corrections for the manuscript

1. **Zhang-style on INCART.** The 0.093 in the draft is one three-seed ensemble. The 20 single seeds give a mean pooled S-F1 of **0.33, from 0.01 to 0.60** (without P15: 0.17). Per patient 0.19, not 0.10. With one estimator everywhere (major 7) this number must be used. Saenz-Cogollo changes little: per patient 0.13, pooled 0.21.
2. **Tuned thresholds on INCART now exist for all five methods** (own decision → tuned): Alforja & Aban 0.37 → 0.31, Wang 0.20 → 0.23, Mondéjar-Guerra 0.18 → 0.16, Saenz-Cogollo 0.13 → 0.16, Zhang-style 0.19 → 0.25. After tuning no pair is separated (0 of 6, 0 of 10).

With 20 seeds of Saenz-Cogollo (one model in notebook 41), PR-AUC on DS2 separates 1 of 10 pairs, not 0 (Holm p 0.0499, a borderline value).

## Limits

* Settings (loss, C, alpha, features) were chosen for the published version, which can favour it a little.
* For Saenz-Cogollo and Zhang-style the added inputs are our choice.
* The beat window still shows about 0.3 s after the R peak.
* Not significant does not mean no effect: DS2 has 16 records with S beats and INCART 19 patients.

**Suggested sentence:** "Removing the interval to the next beat from the three methods that use it, or adding it to the two that do not, changed mean per-record S-F1 by 0.00 to 0.09 and left the order of Alforja and Aban, and the separated pairs on SVDB, unchanged."
