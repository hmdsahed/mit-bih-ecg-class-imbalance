# Notebook 41: major review (thresholds, sparse records, effect sizes, record 232), 2026-12-27

**Everything here is exploratory.** Plan `docs/PLAN_41_major_review.md`, committed before the new numbers. New training: DS1 folds only, to choose thresholds. Our CNN is not included.

## Which claims must change?

| Claim in draft v24 | Verdict |
|---|---|
| The RR rule beats four of five methods on SVDB | **Narrow it.** Still true for S-F1 after every method got the same DS1 tuning. Not true without a threshold: by PR-AUC the rule is above two methods, equal to two and below Alforja & Aban |
| Mondéjar-Guerra is above Wang and Saenz-Cogollo on SVDB | **Must change.** This comes from its operating point. It disappears after tuning, and by PR-AUC Wang is above Mondéjar-Guerra |
| Alforja & Aban is first per record on DS2 | **Qualify.** Third when only records with 8 to 20 or more S beats count; first in all other cases |
| Per-record S-F1 separates 0 of 6 primary pairs on DS2 | **Stays**, also with tuned thresholds. But say "by S-F1": PR-AUC separates 2 of 6 (0 of 10 with Zhang-style) |
| Removing any INCART patient but P15 changes S-F1 by at most 0.06 | **Wrong** for Alforja & Aban: +0.10 without P05 |
| Alforja & Aban is among the best on SVDB | **Stronger**: first with its own decision, with tuned thresholds and by PR-AUC |

## A. One S threshold per method, tuned on DS1 (major 2)

S if the S probability is at least t; t = best mean per-record S-F1 on DS1, from models that did not see the record.

| Method | t | DS2: own / tuned / PR-AUC | SVDB: own / tuned / PR-AUC | False S/h on SVDB: own / tuned |
|---|---|---|---|---|
| Alforja & Aban | 0.070 | 0.39 / 0.48 / 0.69 | 0.45 / 0.59 / 0.69 | 7 / 67 |
| Wang | 0.040 | 0.32 / 0.29 / 0.55 | 0.25 / 0.37 / 0.58 | 2 / 27 |
| Mondéjar-Guerra | 0.325 | 0.30 / 0.26 / 0.35 | 0.39 / 0.30 / 0.47 | 110 / 163 |
| Zhang-style | 0.110 | 0.20 / 0.36 / 0.51 | 0.20 / 0.39 / 0.61 | 1 / 13 |
| Saenz-Cogollo | 0.165 | 0.19 / 0.19 / 0.26 | 0.19 / 0.32 / 0.38 | 18 / 68 |
| RR rule, t = 0.81 | | 0.29 / 0.29 / 0.43 | 0.52 / 0.52 / 0.54 | 153 / 153 |

Mean per record. RR rule against each method (difference = method minus rule, Holm over 5):

| Method | SVDB, own decision | SVDB, tuned | SVDB, PR-AUC |
|---|---|---|---|
| Wang | -0.28 (< 0.001) | -0.15 (< 0.001) | +0.03 (0.30) |
| Mondéjar-Guerra | -0.14 (< 0.001) | -0.23 (< 0.001) | -0.07 (0.006) |
| Saenz-Cogollo | -0.33 (< 0.001) | -0.21 (< 0.001) | -0.17 (< 0.001) |
| Zhang-style | -0.32 (< 0.001) | -0.13 (0.010) | +0.06 (0.17) |
| **Alforja & Aban** | -0.07 (0.11) | +0.06 (0.061) | **+0.14 (< 0.001)** |

* On DS2 the rule differs from no method, tuned (Holm p ≥ 0.23) or by PR-AUC (Alforja & Aban +0.25, Holm p 0.051).

| Pairs separated (Holm) | DS2, 6 primary | DS2, 10 | SVDB, 6 primary | SVDB, 10 |
|---|---|---|---|---|
| Own decision | 0 | 0 | 4 | 6 |
| Tuned on DS1 | 0 | 0 | 3 | 4 |
| PR-AUC | 2 | 0 | 6 | 9 |

* **After tuning, every separated SVDB pair contains Alforja & Aban** (+0.20 to +0.29, all < 0.001). The other four are not separated from each other.
* On DS2, PR-AUC puts Alforja & Aban above Mondéjar-Guerra (+0.33, Holm p 0.042) and Saenz-Cogollo (+0.42, 0.031).
* **Limits.** Tuning helps on SVDB for four methods but not everywhere: Mondéjar-Guerra gets worse on both databases, Wang on DS2 and Alforja & Aban on INCART (0.37 to 0.31). It also raises false S labels. The threshold comes from models trained on three quarters (Alforja: four fifths) of DS1. Saenz-Cogollo has only 45 different S probabilities, which lowers its PR-AUC. For Mondéjar-Guerra and Saenz-Cogollo these scores come from one saved model.
* **Not possible now:** Mondéjar-Guerra, Saenz-Cogollo and Zhang-style on INCART. Their probabilities were not saved there, and the ECG signals are not stored here. No retraining is needed, only a new prediction run.

## B. Zhang-style with one estimator (major 7)

| 20 seeds | DS2 | Without 232 | SVDB | Per record: DS2 | Without 232 | SVDB |
|---|---|---|---|---|---|---|
| Original | 0.617 | 0.264 | 0.223 | 0.340 | 0.307 | 0.231 |
| Strict | 0.414 | 0.231 | 0.185 | 0.204 | 0.184 | 0.203 |

Use these everywhere. The three-seed ensemble (0.633, without 232 0.083) exists only for the first analysis and for INCART (0.093). The primary analysis does not contain this method.

## C. Records with few S beats (major 1)

Mean per-record S-F1; rank of Alforja & Aban with 95% interval.

| At least | DS2: records | Alforja | Mondéjar | Wang | Rank | Without 232: Alforja | Mondéjar | Wang | Rank |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | **0.39** | 0.30 | 0.32 | 1 [1, 4] | **0.42** | 0.26 | 0.28 | 1 [1, 2] |
| 2 | 13 | **0.41** | 0.35 | 0.28 | 1 [1, 4] | **0.44** | 0.31 | 0.22 | 1 [1, 2] |
| 3 | 12 | **0.44** | 0.37 | 0.29 | 1 [1, 4] | **0.48** | 0.32 | 0.23 | 1 [1, 2] |
| 5, 6 | 11 | **0.43** | 0.39 | 0.31 | 1 [1, 5] | **0.47** | 0.34 | 0.25 | 1 [1, 2] |
| 8, 10, 20 | 8 | 0.37 | **0.45** | 0.40 | 3 [1, 5] | **0.43** | 0.38 | 0.32 | 1 [1, 4] |
| 30 | 6 | **0.49** | 0.47 | 0.45 | 1 [1, 5] | **0.58** | 0.39 | 0.35 | 1 [1, 2] |

* The reviewer's corrected numbers are right.
* **SVDB and INCART:** Alforja & Aban is first at every minimum (1 to 50 and 1 to 30), also without P15.
* **Shrinkage** (beta-binomial model over records): DS2 Alforja & Aban 0.42 [0.24, 0.59], Mondéjar-Guerra 0.33, Wang 0.30; first in 78% of draws. Also first on SVDB (0.46) and INCART (0.38).
* Suggested sentence: "Alforja and Aban had the highest mean per-record S-F1 on DS2, but its rank interval was 1 to 4, and it was third among the eight records with at least 20 S beats, where record 232 weighs more."

## D. Effect sizes (major 4) and Figure 5 (minor 6)

`41_effect_sizes.csv` has all pairs and protocol effects with 95% intervals, all seeds, on DS2 (with and without 232), SVDB and INCART. `41_fig5_effect_sizes.pdf` is the new Figure 5 with Alforja & Aban, from all seeds.

* Primary pairs on DS2: differences 0.02 to 0.20, median half-width of the ten 95% intervals 0.17 (SVDB 0.08).
* **With 0.10 as the smallest difference of interest, no DS2 pair is equivalent.** DS2 leaves the question open. It does not show that the methods are equal.
* In Figure 5 the Zhang-style protocol effect without record 232 is not filled: Holm over four protocol effects gives 0.071. The draft's 0.036 is over the two planned tests. Say which family the figure uses.

## E. Record 232 (major 8)

| Median | Previous RR | / mean of 5 min | / median of last 10 |
|---|---|---|---|
| S beats, record 232 | 0.73 s | 0.72 | **0.99** |
| S beats, other DS2 records | 0.48 s | 0.68 | 0.68 |
| N beats, other DS2 records | 0.79 s | 1.00 | 1.00 |

* **87% of the S beats in 232 are in runs of 3 or more** (1,200 of 1,382). Their interval is normal in seconds. It looks early only against a mean, which the long pauses pull up.
* **Alforja & Aban divides by the median of the last 10 intervals.** That median is the S interval itself, so the S beats look normal (0.99). The other methods use means.
* **But this is not the whole cause. I tested it.** With the mean instead of the median, retrained, the model finds only 2.5% of the S beats (0.5% before). With all RR features replaced by those of DS1 S beats it finds 30%, with the beat shape replaced 15%. So several features together say "normal". Do not write that the median explains the miss.
* **Runs are harder outside 232 too.** Share found by Alforja & Aban, isolated S beats against runs of 3 or more: other DS2 records 72% and 22%, SVDB 42% and 11%, INCART without P15 83% and 28%. Mondéjar-Guerra finds 62% of the run beats on SVDB, the others 5% to 11%. DS2 has only 73 run beats in 3 records outside 232.
* **INCART P15 is not like 232:** 98% of its S beats are isolated and clearly early (0.59 of the 5-minute mean).

## F. Minor points

* **0.20 to 0.55 against 0.18 to 0.43:** the first range used the single models and included our CNN (0.20). Seed means, five published methods: falls of 0.18 to 0.43, and a rise of 0.18 for Alforja & Aban. Single models: falls of 0.36 to 0.55. On SVDB no record changes S-F1 by more than 0.04.
* **Figure 6:** the reviewer's reading is right. Without P05, which has no S beats but many false S labels, Alforja & Aban rises from 0.48 to 0.58.
* **Saenz-Cogollo rises without P15** (0.21 to 0.27); its largest change comes from P10 (-0.12).

## G. Next RR interval on and off (major 6), cost only

Wang, Mondéjar-Guerra and Alforja & Aban use the next RR; strict Saenz-Cogollo and Zhang-style do not. Both versions of all five need about 1.5 hours of training on this machine, plus the notebook. It is worth doing: it would show whether this input explains the lead of Alforja & Aban.
