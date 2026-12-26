# Notebook 34: second-round referee report, 2026-12-26

No training. The 20 Zhang-style seeds per protocol and the 10 CNN seeds of notebook 33 were run on SVDB. All weights were saved. Plan committed first (`9679826`), analysis code before the scores existed (`ba13c92`). Check: notebook 27's weights reproduce notebook 31's SVDB decisions exactly (0 of 184,388 differ for all 6 seeds).

## Comment 1: DS2 and SVDB in one table (planned, primary = column d)

Holm p over the six pairs, mean per-record S-F1. Strict models. **Bold** = below 0.05.

| Pair | DS2 (a) | DS2 (b) | DS2 (c) | **DS2 (d)** | SVDB (a) | SVDB (b) | SVDB (c) | **SVDB (d)** |
|---|---|---|---|---|---|---|---|---|
| Mondéjar vs Saenz | 0.086 | 0.21 | 0.21 | 0.21 | **< 0.001** | **< 0.001** | **< 0.001** | **< 0.001** |
| Mondéjar vs Zhang-style | **0.038** | 0.33 | 0.43 | 0.50 | **< 0.001** | **< 0.001** | **< 0.001** | **< 0.001** |
| Mondéjar vs CNN | 0.35 | 0.36 | 0.43 | 0.50 | 0.74 | 0.96 | 1.00 | 1.00 |
| Saenz vs Zhang-style | 0.35 | 0.56 | 1.00 | 1.00 | **0.027** | 0.35 | 1.00 | 1.00 |
| Saenz vs CNN | 0.086 | 0.13 | 0.13 | 0.13 | **0.002** | **< 0.001** | **< 0.001** | **< 0.001** |
| Zhang-style vs CNN | **0.018** | **0.033** | 0.082 | 0.097 | **< 0.001** | **< 0.001** | **< 0.001** | **< 0.001** |
| **pairs separated** | **2** | **1** | **0** | **0** | **5** | **4** | **4** | **4** |

(a) Wilcoxon, the paper's models. (b) Paired t-test, the paper's models. (c) Paired t-test, scores averaged over the new seeds, no seed term. (d) Crossed t-test over records and seeds.

* **Like for like it is 0 of 6 against 4 of 6.** The four: Mondéjar and the CNN each beat Saenz and Zhang-style. Differences 0.18 to 0.20.
* **The referee was right to ask about the test.** On DS2, one pair is lost by the change of test (a to b) and the other by the change of models (b to c). Adding the seed term changes little (0.082 to 0.097). So "none once training variance was included" gives the wrong reason.
* **A fourth pair is now firm on SVDB** (Mondéjar vs Zhang-style). Saenz vs Zhang-style is not shown: mean S-F1 0.198 and 0.203.
* **Number of records.** The same test on random sets of 16 SVDB records separates 1.1 pairs on average, and none in 46% of sets.
* **The paper's 3-seed design with other seeds** separates 0.7 pairs on DS2 and 4.0 on SVDB on average.

## New: the Zhang-style protocol effect is not seen on SVDB (planned, secondary)

| Strict minus original, mean per-record S-F1 | strict | original | difference [95% CI] | p |
|---|---|---|---|---|
| DS2, all seeds (notebook 33) | 0.20 | 0.34 | -0.14 [-0.24, -0.04] | 0.010 |
| **SVDB, all seeds** | 0.20 | 0.23 | -0.03 [-0.08, 0.03] | 0.34 |
| SVDB, without the seeds that collapsed on DS2 | 0.26 | 0.23 | +0.02 [-0.03, 0.07] | 0.42 |

p-values are uncorrected (DS2: Holm 0.020 in notebook 33). The paper should limit this effect to DS2. We did not test whether the two databases differ from each other.

## Comment 2: collapsed runs (exploratory)

* **The report is right.** They account for 0.05 of 0.14, or 39% (95% interval of that part 0.00 to 0.12). Write "partly", not "largely". Fisher p = 0.127, so "collapsed more often" is only a tendency.
* **Collapse is real, not only a DS2 accident.** The 7 strict seeds that collapsed on DS2 are also poor on SVDB (pooled S-F1 0.08 against 0.24 for the other 13). Over the 20 seeds the two databases agree (Spearman 0.85).
* **A DS1-only definition is possible but misses most.** Validation S-F1 below half of the arm's median flags 2 strict seeds; both collapsed on DS2, but 5 other collapsed seeds pass. It flags none of the original seeds, whose validation beats come from the training patients. Without the flagged seeds the DS2 effect is -0.12 (p 0.020).

## Comment 5: medians and order (exploratory)

| Strict method | DS2 pooled | DS2 median per record | SVDB pooled | SVDB median per record |
|---|---|---|---|---|
| CNN | 0.469 (4th) | 0.380 (1st) | 0.325 (2nd) | 0.299 (2nd) |
| Mondéjar-Guerra | 0.551 (3rd) | 0.211 (2nd) | 0.453 (1st) | 0.352 (1st) |
| Saenz-Cogollo | 0.642 (1st) | 0.115 (3rd) | 0.205 (3rd) | 0.116 (3rd) |
| Zhang-style | 0.633 (2nd) | 0.000 (4th) | 0.147 (4th) | 0.000 (4th) |

The report's values read by eye are correct. Per-record **means** give the same orders as the medians. Kendall tau between the DS2 and SVDB orders: per record +0.67, pooled -0.33. Four methods only, so this is an observation.

## Minor comments

* **3, concentration.** In notebook 32, one record with at least 20 S beats was picked at random and its counts were multiplied by one factor, so that it held 75% of the S beats of the set; no beat was moved. 1,000 draws for 16, 30 and 50 records, and 1,000 choices of the dominant record for all 73. The unchanged per-record result **follows from the design**. Only the effect on the pooled score is a finding.
* **4, mixed model.** The method-by-record term is **already in it**: each record has one random effect per method, with free variances and correlation. Without the term, all 6 DS2 pairs would look significant for both detection and false alarms, instead of 4 and 4. Suggested text: "logit(p) = method mean + u(record, method), where the two effects of a record are bivariate normal with free variances and correlation."
* **5, record 232.** 398 is the number of N beats: 397 right bundle branch block beats and one nodal escape beat (symbol j, at 1,256 s), which AAMI counts as N. Section 3.1 is right about the bundle branch beats; "the other beats" are 398.

## Suggested sentences

1. Abstract: "With training variance included, the same record-level test separated none of 6 pairs of methods on DS2 and 4 of 6 on SVDB."
2. "On DS2 the paper's primary Wilcoxon test separated 2 pairs. Neither remained with a t-test on 20 and 10 new training seeds, even before seed variance was added, so these two results depend on the test and on the trained models."
3. "The drop of the Zhang-style model under the strict protocol came partly (about 40%) from collapsed runs, and was not seen on SVDB (-0.03, 95% CI -0.08 to 0.03)."

## Limits

* The DS2 columns were known before this plan; only the SVDB scores of the new seeds were new. SVDB itself had been used in notebook 31.
* One Zhang-style seed is one model, one CNN seed is four. The paper's models average three seeds, so (a, b) and (c, d) do not score the same thing.
* SVDB gives no patient identifiers; some records may share a patient.

Files: `34_DS2_SVDB_pairs.pdf/.png` (figure), `34_six_pairs.csv` (full table), one CSV per other table, `34_seeds_SVDB.parquet` (per beat).
