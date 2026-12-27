# Notebook 35: third practice reviewer report, 2026-12-26

**All results here are exploratory**: planned after the main results were known (plan `17598a0`, before any new number). No neural network was trained. New: 20 forest seeds for Saenz-Cogollo, ranking intervals, INCART per patient. Checks: all seven models of the paper's main table reproduced; the forest with seed 42 repeats the paper's decisions exactly (0 of 49,691 on DS2 for both protocols, 0 of 184,455 on SVDB).

## Major 2: Zhang-style over 20 seeds

**Both numbers of the report are correct, but they compare different things.** -0.27 is one 3-seed ensemble per protocol; -0.03 is the mean of 20 single models.

| Pooled S-F1 without 232 | original | strict | difference |
|---|---|---|---|
| Paper's 3-seed ensemble | 0.351 | 0.083 | -0.27 |
| 20 single seeds, mean | 0.264 | 0.231 | -0.03 [-0.18, 0.07] |
| All 3-seed ensembles from the new seeds, median | 0.305 | 0.256 | -0.04 (middle 95%: -0.26 to 0.14) |

* Only 2% of the possible 3-seed ensembles show a drop as large as the paper's. It was an unlucky draw. **I agree: make the 20 seeds the main result.**
* **Do not read -0.03 as "no effect".** The interval is wide, and the per-record score still falls without 232 (0.31 to 0.18, p 0.036 in notebook 33).

**Main table with seeds** (mean, SD over seeds in brackets). V-F1, macro-F1 without 232 and ranges: `35_main_table.csv`, `35_main_table_long.csv`.

| Method | Protocol | Seeds | S Se | S +P | S-F1 | S-F1, no 232 | V-F1 | Macro-F1 | Per-record S-F1 |
|---|---|---|---|---|---|---|---|---|---|
| Mondéjar-Guerra | original | none | 85.1 | 48.6 | 0.619 | 0.289 | 0.943 | 0.673 | 0.381 |
| | strict | none | 89.9 | 39.8 | 0.551 | 0.189 | 0.871 | 0.593 | 0.301 |
| Saenz-Cogollo | original | 20 | 78.1 (1.6) | 66.9 (0.9) | 0.720 (0.011) | 0.319 (0.010) | 0.912 (0.003) | 0.713 (0.016) | 0.217 (0.020) |
| | strict | 20 | 66.9 (0.8) | 60.3 (0.7) | 0.635 (0.006) | 0.208 (0.011) | 0.817 (0.002) | 0.615 (0.003) | 0.193 (0.009) |
| Zhang-style | original | 20 | 68.2 (18.5) | 57.7 (9.2) | 0.617 (0.143) | 0.264 (0.078) | 0.848 (0.045) | 0.632 (0.054) | 0.340 (0.048) |
| | strict | 20 | 39.5 (31.3) | 54.6 (21.2) | 0.414 (0.288) | 0.231 (0.105) | 0.790 (0.079) | 0.549 (0.072) | 0.204 (0.122) |
| Our CNN | strict | 10 | 66.5 (16.7) | 43.0 (7.7) | 0.520 (0.103) | 0.267 (0.029) | 0.841 (0.042) | 0.582 (0.037) | 0.410 (0.033) |

**This changes two sentences of the paper.** Strict Zhang-style is now last on the full DS2 (not second) and second without 232 (not last). Record 232 carries 44% (strict Zhang-style) to 67% (strict Saenz-Cogollo) of the score, 49% for the CNN, so minor comment 2 is also right: write "44% to 67%", not "about half or more".

## Major 6: protocol effect by factor

| Method | Factor switched on | Pooled S-F1 | Pooled, no 232 | Per-record S-F1 [95% CI] | False alarms, ratio |
|---|---|---|---|---|---|
| Mondéjar-Guerra | AAMI labels | +0.016 | +0.012 | -0.01 [-0.04, 0.03] | 0.8 |
| | past-only RR | -0.005 | -0.020 | -0.04 [-0.11, 0.02] | 1.3 |
| | ensemble chosen on DS1 | **-0.078** | **-0.092** | -0.03 [-0.12, 0.05] | **2.8** |
| Saenz-Cogollo | number of features chosen on DS1 | **-0.085** | **-0.111** | -0.02 [-0.09, 0.04] | **2.3** |
| Zhang-style | validation on other patients | -0.051 | +0.022 | -0.03 [-0.18, 0.11] | 0.7 |
| | past-only RR | -0.152 | -0.055 | -0.10 [-0.23, 0.03] | 0.7 |

**"Strict" is three different interventions.** For the two published reproductions, the cost comes from no longer choosing the model on DS2, and shows up as more false alarms. Past-only RR costs Mondéjar-Guerra almost nothing; Saenz-Cogollo already normalised RR with past beats only. For Zhang-style no single step is significant. The steps were switched on in one order only. False alarms: ratio of (1 + alarms per hour).

## Major 7: records with few S beats

Tests with 1. all records, 2. at least 8 S beats, 3. at least 20, 4. at least 30, 5. weight min(n, 20), 6. weight sqrt(n):

| Conclusion on per-record S-F1 | Result |
|---|---|
| DS2, Zhang-style falls under the strict protocol | **holds in all 6** (Holm p 0.002 to 0.031) |
| DS2, pairs of methods | 0 of 6 pairs in five versions; 1 of 6 with at least 30 S beats (CNN above Zhang-style, 0.033, only 6 records) |
| SVDB, pairs of methods | **the same 4 of 6 pairs in all 6 versions** |

**The criticism is right for DS2, not for SVDB**: 8 of 16 DS2 records have 1 to 7 S beats, but only 2 of 73 on SVDB. Versions 5 and 6 average over the seeds and do not count training variance.

Next to S-F1 (seeds included, pairs separated of 6):

| | S-F1 | detection | false alarms |
|---|---|---|---|
| DS2 | 0 | 3 | 5 |
| SVDB | 4 | 5 | 6 |

I agree that both outcomes belong beside S-F1. They show **why** S-F1 hides differences: Mondéjar-Guerra finds many more S beats (sensitivity +0.48 against Saenz-Cogollo) but raises about 4 times the false alarms.

## Major 8: without our CNN (3 pairs)

| Holm p over 3 pairs, per-record S-F1 | DS2, Wilcoxon | DS2, seeds | SVDB, Wilcoxon | SVDB, seeds |
|---|---|---|---|---|
| Mondéjar vs Saenz | 0.043 | 0.107 | < 0.001 | < 0.001 |
| Mondéjar vs Zhang-style | 0.023 | 0.33 | < 0.001 | < 0.001 |
| Saenz vs Zhang-style | 0.18 | 0.88 | 0.014 | 0.77 |

**The main message stays**: with seeds, 0 of 3 on DS2 against 2 of 3 on SVDB. With the paper's Wilcoxon test, two DS2 pairs fall below 0.05, one of them only because fewer pairs are corrected. So the two faithful reproductions are borderline on DS2 (0.043 to 0.14, by test and family), not "the same".

## Major 9: ranking intervals and forest seeds

**For a fixed number of features, forest seeds hardly matter.** Pooled S-F1 over 20 seeds: original 0.687 to 0.731, strict 0.621 to 0.646. Seed 42 was a little lucky (higher than 18 of 20 for both).

**But the seed decides the number of features.** Repeating the DS1 choice with 10 other seeds gives 3 features three times, 4 six times and 5 once; the paper's seed 42 gives 3. The cross-validated scores of 3 and 4 features are almost equal (0.496 and 0.498). With 4 features the strict DS2 score is 0.665 instead of 0.642, and 0.280 instead of 0.204 without 232 (seed 42, notebook 32). So the strict drop of Saenz-Cogollo without 232 is about -0.04 or -0.11, depending on a near tie. Keep 3 (it was fixed first) and add one sentence.

**95% interval of the rank** (records and seeds resampled):

| Strict method | DS2 pooled | SVDB pooled | DS2 per record | SVDB per record |
|---|---|---|---|---|
| Mondéjar-Guerra | 2 [1, 4] | 1 [1, 2] | 2 [1, 3] | 2 [1, 2] |
| Saenz-Cogollo | 1 [1, 4] | 3 [3, 4] | 4 [3, 4] | 4 [3, 4] |
| Zhang-style | 4 [1, 4] | 4 [3, 4] | 3 [2, 4] | 3 [3, 4] |
| CNN | 3 [1, 4] | 2 [1, 2] | 1 [1, 2] | 1 [1, 2] |

* **On DS2 the pooled score does not rank these methods at all**: every method can take every place.
* On SVDB two groups are clear: Mondéjar-Guerra and the CNN above Saenz-Cogollo and Zhang-style.
* **Be careful with "the ranking changes between DS2 and SVDB".** The agreement of the two pooled orders (Kendall tau) is 0.00 with interval -0.67 to 0.67. Safer: "DS2 cannot rank them; SVDB separates two groups."

## Minor 1 and 4

* **Record 222: the report is right**, 209 of 455 = 46%. Without 232 and 222, S-F1 is 0.12 to 0.27 for every model. In terms of S beats, DS2 is worth 1.7 equal records, 3.9 without 232, 6.8 without both; SVDB 21. Suggested: report per-record scores or a leave-one-record-out table, not only "without 232".
* **An INCART patient-level test is possible**: 19 of 32 patients have S beats, though 7 have only 1 to 3. Wilcoxon + Holm over 6 pairs: only the CNN above Mondéjar-Guerra (p 0.008; 17 of 19 patients; mean difference 0.08), also without P15 (0.014), but not with a t-test (0.067) or with the 12 patients that have 8 or more S beats (0.31). Weak evidence. Detection: 4 of 6 pairs; false alarms: 5 of 6. The models have no seeds here.

## Where I disagree with the report

1. Major 2: -0.27 and -0.03 are not the same quantity, and -0.03 is not evidence of no effect.
2. Major 7: true for DS2, but with seeds included the Zhang-style protocol effect does not depend on the small records, and SVDB hardly has any. (The two DS2 pairs of the paper's Wilcoxon test do depend on them: notebook 30.)
3. Major 9: forest seeds were a fair question. The effect on S-F1 is about 0.01; the weak point is the choice of the number of features, not the forest.

## Suggested primary analysis per question (major 5)

* Protocol effect: per-record S-F1, test over records and 20 seeds.
* Pairs of methods: per-record S-F1, test over records and seeds, six pairs, on DS2 and on SVDB.
* Everything else secondary or exploratory. Then Zhang-style against the CNN on DS2 is p 0.097, and contribution 1 and section 4.5 agree. Say openly that this choice was made after seeing the results; in the seed plan the primary test had two comparisons (p 0.020).

## Limits

* Four methods, only two of them faithful reproductions. No analysis here can answer major 1 (more published methods) or separate population, lead and sampling rate on SVDB (major 3).
* Many tests on the same records. Read p-values near 0.05 as "unclear".
