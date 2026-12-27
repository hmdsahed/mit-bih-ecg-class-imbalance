# Notebook 37: referee report (major revision), 2026-12-27

**Everything here is exploratory**: all main results were known. Plan `6f5cba0`, before the new numbers; one addition (second threshold of the RR rule) after its DS1 curve and before any test score. No neural network was trained. Check: every model gives the S-F1 of draft v13, with and without record 232.

## Is the report right?

| Comment | Verdict |
|---|---|
| 1. "Same two methods on top" | **Right.** False for means, true only for medians |
| 2. Table 8 broken | **Right.** The Wilcoxon column was missing |
| 3. Figure 6 and Table 7 use the lost CNN | **Right**, for all CNN rows of Figure 6 and the Wang − CNN row of Table 7. The other CNN rows of Table 7 were correct |
| 4. Prevalence | **Largely right**, with one objection (below) |
| 7. Every significant DS2 difference in S-F1 involves Zhang-style | **Right for S-F1**, not for detection and false alarms |
| 9. S-F1 is fragile, use detection and false alarms | **Right**, and it strengthens the paper |

## A. Corrections (comments 1 to 3)

New Figure 6: `37_figure6_two_estimates.pdf/.png`, data `37_figure6_table7.csv`. No significance decision changes.

| Pooled difference [95% CI], saved CNN | Full DS2 | Without 232 |
|---|---|---|
| **Wang − CNN** (was +0.193 and +0.015) | **+0.233 [-0.155, 0.346]** | **-0.010 [-0.235, 0.148]** |
| Mondéjar − CNN | +0.082 [-0.198, 0.215] | -0.084 [-0.228, 0.067] |
| Saenz − CNN | +0.173 [-0.197, 0.303] | -0.069 [-0.243, 0.054] |
| Zhang-style − CNN | +0.163 [-0.324, 0.292] | -0.190 [-0.365, 0.011] |

Small point: with exact handling of ties, the protocol p-value of Saenz-Cogollo is 0.654 (not 0.638), and 0.713 (not 0.695) without 232. Mondéjar-Guerra and Zhang-style do not change.

**Table 8, complete** (Holm over 10; difference = planned seed analysis). Counting the 20 forest seeds of Saenz-Cogollo changes no decision, so it need not be "fixed".

| Pair | DS2 diff | Wilcoxon | Seeds (planned) | Seeds, all | SVDB diff | Wilcoxon | Seeds (planned) | Seeds, all |
|---|---|---|---|---|---|---|---|---|
| Wang − Mondéjar | +0.02 | 1.00 | 1.00 | 1.00 | -0.14 | **0.015** | **0.003** | **0.003** |
| Wang − Saenz | +0.12 | 1.00 | 1.00 | 0.79 | +0.05 | 1.00 | 0.62 | 0.52 |
| Wang − Zhang-style | +0.12 | 0.069 | 0.39 | 0.34 | +0.04 | **0.007** | 0.62 | 0.52 |
| Wang − CNN | -0.09 | 1.00 | 1.00 | 0.83 | -0.15 | **< 0.001** | **< 0.001** | **< 0.001** |
| Mondéjar − Saenz | +0.10 | 0.15 | 0.39 | 0.29 | +0.19 | **< 0.001** | **< 0.001** | **< 0.001** |
| Mondéjar − Zhang-style | +0.10 | 0.069 | 1.00 | 0.83 | +0.18 | **< 0.001** | **< 0.001** | **< 0.001** |
| Mondéjar − CNN | -0.11 | 1.00 | 1.00 | 0.83 | -0.01 | 1.00 | 1.00 | 1.00 |
| Saenz − Zhang-style | 0.00 | 0.88 | 1.00 | 1.00 | 0.00 | **0.040** | 1.00 | 1.00 |
| Saenz − CNN | -0.21 | 0.15 | 0.23 | 0.18 | -0.20 | **0.005** | **< 0.001** | **< 0.001** |
| Zhang-style − CNN | -0.21 | **0.031** | 0.16 | 0.16 | -0.19 | **< 0.001** | **< 0.001** | **< 0.001** |
| **Separated** | | 1 | 0 | 0 | | 8 | 6 | 6 |

**Order.** Mean per record: DS2 CNN 0.41, Wang 0.32, Mondéjar 0.30; SVDB CNN 0.40, Mondéjar 0.39, Wang 0.25. Use the mean everywhere (it is what the seed test tests) and write: "our CNN had the highest mean per-record S-F1 on both databases; the second place changed."

## B. Record 232 and prevalence (comment 4)

S prevalence falls from 3.70% to 0.95% without 232. Mean over seeds; Se and FPR (false S / non-S beats) in %.

| Method | Protocol | Se full / no 232 | FPR full / no 232 | S-F1 full | S-F1 no 232 | Expected from prevalence alone | Share of the drop from prevalence [95% CI] |
|---|---|---|---|---|---|---|---|
| Wang | original | 79.3 / 46.8 | 1.71 / 1.72 | 0.710 | 0.294 | 0.453 | 54% [23, 70] |
| | strict | 81.0 / 47.2 | 2.23 / 2.25 | 0.678 | 0.248 | 0.393 | 58% [27, 72] |
| Mondéjar-Guerra | original | 85.1 / 64.2 | 3.45 / 2.68 | 0.619 | 0.289 | 0.312 | 86% [71, 101] |
| | strict | 89.9 / 60.0 | 5.23 / 4.54 | 0.551 | 0.189 | 0.244 | 76% [62, 96] |
| Saenz-Cogollo | original | 78.1 / 47.9 | 1.49 / 1.46 | 0.720 | 0.319 | 0.469 | 56% [15, 81] |
| | strict | 66.9 / 32.0 | 1.69 / 1.69 | 0.635 | 0.208 | 0.390 | 47% [26, 63] |
| Zhang-style | original | 68.2 / 44.6 | 1.84 / 1.86 | 0.617 | 0.264 | 0.374 | 61% [36, 76] |
| | strict | 39.5 / 29.6 | 1.00 / 1.01 | 0.414 | 0.231 | 0.288 | 66% [24, 120] |
| Our CNN | strict | 66.5 / 68.8 | 3.35 / 3.37 | 0.520 | 0.267 | 0.259 | 105% [64, 143] |

The share depends on which part is changed first; the table gives the average of both orders (`37_prevalence_split.csv` has both).

* **The report's four estimates are correct** (0.25, 0.39, 0.39, 0.26 against 0.24, 0.39, 0.39, 0.26). "One patient carries 44% to 67% of the score" must go: F1 is not a sum.
* **About half to three quarters of the drop is prevalence** for the four reproduced methods, and all of it for our CNN.
* **What remains is real.** The reproduced methods find S beats much better in record 232 than elsewhere: without it, sensitivity falls by 10 to 35 points. The CNN's does not fall. False-positive rates hardly change, except for Mondéjar-Guerra.
* **My objection:** prevalence is not a separate confounder here. DS2 has 3.7% S beats *because of* record 232. Both parts are effects of that patient; they mean different things. Prevalence says that a published S-F1 cannot be compared with one from another test set. Sensitivity says that the method works better in that patient.
* **At one fixed prevalence (3.7%)**, S-F1 without 232 is CNN 0.54, Wang 0.46, Mondéjar 0.43, Saenz 0.36, Zhang-style 0.35. SVDB and INCART: `37_fixed_prevalence.csv`.

Suggested sentence: "Without record 232, pooled S-F1 fell by 0.18 to 0.43 under the strict protocol. Part of this is arithmetic, because S prevalence falls from 3.7% to 0.95%; prevalence alone explains 47% to 76% of the drop for the reproduced methods and all of it for our CNN. The rest is lower sensitivity outside record 232 (for example 81% to 47% for Wang 2020)."

## C, D. Three exact reproductions, three outcomes (comments 7, 8, 9)

Seeds included, Holm over 3 pairs.

| DS2 | S-F1 | Detection (Se) | False alarms (ratio) |
|---|---|---|---|
| Wang − Mondéjar | +0.02 (0.83) | **-0.37 (0.002)** | **0.08 (< 0.001)** |
| Wang − Saenz | +0.13 (0.26) | +0.11 (0.34) | **0.34 (0.027)** |
| Mondéjar − Saenz | +0.11 (0.11) | **+0.48 (0.001)** | **4.2 (0.001)** |

* **DS2 S-F1 separates 0 of 3 pairs, SVDB 2 of 3.** The main message does not need Zhang-style.
* **But DS2 can separate these methods on detection (2 of 3) and false alarms (3 of 3)**, also with the Wilcoxon test and the mixed model. So write "DS2 cannot rank methods by S-F1", not "DS2 cannot compare methods". Mondéjar-Guerra finds more S beats and raises many more false alarms, and S-F1 hides this trade.
* **Protocol effect, exact reproductions, Holm over 3:** S-F1 none (Mondéjar -0.08, p 0.18; Saenz -0.02; Wang 0.00). False alarms rise for Mondéjar (2.8 times, < 0.001) and Saenz (2.3 times, 0.021), not for Wang (1.2 times, 0.16).
* **Protocol effect on SVDB** can also be given for Saenz-Cogollo: -0.01 [-0.04, 0.02], p 0.60. Not available for Mondéjar and Wang.

I recommend detection and false alarms as co-primary outcomes. A reader wants to know two things: how many S beats are missed, and how often the alarm is wrong. Say openly that this was chosen after seeing the results.

## E. Choice of analysis (comment 6)

Pairs separated on S-F1, over all combinations:

| Methods | DS2, seeds | DS2, Wilcoxon | SVDB, seeds | SVDB, Wilcoxon |
|---|---|---|---|---|
| 5 methods (10 pairs) | 0 | 1 | 6 | 8 |
| First 4 methods (6) | 0 | 2 | 4 | 5 |
| 3 exact + CNN (6) | 0 | 0 | 4 | 4 |
| **3 exact (3)** | **0** | **0** | **2** | **2** |

**Suggested single primary analysis:** the three exact reproductions, per-record S-F1, test over records and seeds, Holm over 3, on DS2 and on SVDB. All other tests: sensitivity or exploratory. The conclusion is the same in every row, which is the best answer to this comment.

## F. Collapse defined on DS1

Rule: validation S-F1 below half of the arm's median. **Flagged: 2 of 20 strict, 0 of 20 original, 0 of 10 CNN** (by DS2: 7, 2, 0). Without the two flagged seeds the DS2 results stay: protocol effect -0.12 [-0.22, -0.02], Holm p 0.040; Zhang-style − CNN -0.19, Holm p 0.040.

**Limit:** DS1 validation hardly predicts DS2 (Spearman 0.30 strict, -0.12 original), and the original protocol validates on training patients, so it can hardly flag a run. Use the DS1 rule as the main definition, and add that most runs that fail on DS2 look normal on DS1.

## G. A simple RR rule (new, important)

A beat is S if its RR interval is shorter than t × the mean RR of the last 5 minutes. No learning except t. Two thresholds from DS1: 0.51 (best pooled S-F1, the planned rule) and 0.81 (best mean per-record S-F1, added before any test score).

| Mean per-record S-F1 (pooled) | DS2 | DS2, no 232 | SVDB | INCART | False S/h, DS2 |
|---|---|---|---|---|---|
| RR rule, t = 0.51 | 0.17 (0.06) | 0.18 (0.17) | 0.07 (0.04) | 0.08 (0.10) | 0 |
| **RR rule, t = 0.81** | 0.29 (0.42) | 0.24 (0.13) | **0.52 (0.49)** | 0.20 (0.14) | 124 |
| Best of the five methods | 0.41 (0.68) | 0.39 (0.27) | 0.40 (0.45) | 0.26 (0.48) | |

* **On SVDB the rule with t = 0.81 beats all five methods** per record (differences 0.13 to 0.33, Holm p ≤ 0.002). It is no knife edge: every t from 0.72 to 0.92 gives more than the best method's 0.40.
* **On DS2 it is not different from any of the five** (Holm p 0.69 or more).
* **Choosing t by pooled DS1 S-F1 fails everywhere.** Even here, a pooled score picked the wrong model. This is a small example of the paper's own message.
* **Limits.** The rule never says V: on DS2, 2,452 of its 6,421 S calls are V beats. It raises 124 (DS2) and 153 (SVDB) false S alarms per hour. The t = 0.81 choice was not in the first plan. SVDB suits it: its S beats are mostly early, and the trained models meet another lead and sampling rate there.

## H. Cross-validation over 44 records (comment 10), estimate only

* **Cost:** about 100 hours on 4 CPU cores for 5 folds × 5 repeats × 10 seeds (CNN 76, Zhang-style 14, Wang 8), about 20 hours for one repeat. A GPU would be faster; not timed. Inner tuning and the two feature-based methods come on top.
* **Gain:** 32 records with S beats instead of 16 (16 instead of 8 with at least 8 S beats). In SVDB, random sets of 32 records separate 4.5 of 10 pairs, sets of 16 only 1.1. MIT-BIH records have fewer S beats, so expect less.
* **Limits:** record 232 would still hold 50% of all S beats. Records 201 and 202 are one patient. The folds share training data, so the simple test is too optimistic. Features and settings that were chosen on DS2 are no longer blind.
* **My advice:** not for this paper. SVDB already answers the question with 73 records. Name it as the recommended design for future work.

## Other minor comments

* **INCART seeds:** Wang is the mean of 20 seeds; Zhang-style and the CNN are one 3-seed ensemble each; Saenz-Cogollo and Mondéjar-Guerra are single models.
* **Comment 5:** I agree. Concentration distorts the *pooled* score; the number of records limits the *per-record* tests. In notebook 32, concentration changed the per-record result by nothing (by design), and 16, 30, 50 and 73 records separated 0.9, 2.6, 4.1 and 5 of 6 pairs.
