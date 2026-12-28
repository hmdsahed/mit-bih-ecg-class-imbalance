# Plan 41: major review of draft v23/v24 (2026-12-27)

**Everything is exploratory.** All main results are known. The coordinator and the reviewer already computed one number from rounded figure values (records with at least 20 S beats on DS2: Mondéjar-Guerra 0.45, Wang 0.40, Alforja & Aban 0.37). Written before any other new number.

Methods: the five published ones (Wang, Mondéjar-Guerra, Saenz-Cogollo, Zhang-style, Alforja & Aban), strict protocol, all seeds where saved. Our CNN is shown in extra rows only.

## A. Rankings against a minimum number of S beats (major 1)
* Mean per-record S-F1 over records with at least 1, 2, 5, 8, 10, 20, 30, 50 S beats; DS2, SVDB, INCART (patients). Rank, 95% rank interval (10,000 draws of records and seeds), share of draws ranked first. All thresholds are reported.
* Shrinkage: per method, a beta-binomial model over records on J = TP / (TP + FP + FN), which is a proportion, with S-F1 = 2J / (1 + J). Counts are averaged over seeds. Estimate: mean S-F1 of the fitted distribution of records. Interval: 1,000 bootstrap draws of records. Limits: beats in one record are not independent, and a method with many false alarms gets a larger denominator.
* If the first place changes with the threshold or with shrinkage, the claim "first per record" must be qualified.

## B. Threshold tuned on DS1 (major 2)
* Every method gets the treatment of the RR rule: one threshold t on the S probability (S if pS >= t), chosen on DS1 by the best mean per-record S-F1. Second choice: best pooled S-F1. DS2, SVDB and INCART are not used.
* DS1 probabilities must come from models that did not see the record. So each strict model is retrained on DS1 folds (`src/ds1_oof.py`): the 4 patient folds of notebook 24, or the authors' 5 folds for Alforja & Aban; seeds 1 to 3 (none for Mondéjar-Guerra). Zhang-style stops training on the fold that is then scored, as in the strict protocol, so its DS1 values are slightly optimistic.
* t from 0.005 to 0.995 in steps of 0.005; score averaged over the seeds; ties: the middle of the best values. The same t is then used for all saved models of the method.
* Tests: records x seeds, on mean per-record S-F1, DS2 and SVDB (INCART only where probabilities are saved). (1) the 10 pairs, Holm 10, and the 6 primary pairs, Holm 6; (2) RR rule (t = 0.81) against the five methods, Holm 5.
* Threshold-free: average precision (PR-AUC) for S in each record; same tests. The RR rule is scored by its ratio.

## C. Effect sizes (major 4)
* Mean difference in per-record S-F1 with 95% interval, from the test over records and seeds, for the 10 pairs on DS2, SVDB and INCART, and for the protocol effects. Also intervals corrected for 10 pairs (Bonferroni).
* Smallest difference of interest: 0.10 (the value already used in the paper's sample-size sentence). A pair is "equivalent" if the 90% interval lies within -0.10 to 0.10, "different" if the 95% interval excludes 0, otherwise "undecided".

## D. Minor 2, 3, 6
Reconcile the effect of record 232; check the leave-one-patient-out numbers on INCART; Figure 5 with Alforja & Aban.

## E. S beats in runs and isolated S beats (major 8)
* Run length = number of consecutive S beats in the annotations. Isolated: 1; couplet: 2; run: 3 or more. Within a run: first beat against later beats.
* Sensitivity of each method per group: record 232, other DS2 records, INCART P15, other INCART patients, SVDB.
* RR explanation: ratio of the previous RR to the mean of 5 minutes and to the median of the previous 10 RR, for S beats and other beats.

## F. Next RR interval on and off (major 6): cost estimate only.

## Amendment (same day, before any result of A to G was computed; only the DS1 models of Saenz-Cogollo and Alforja & Aban had been trained, no score read)
The reviewer corrected the report. Their own numbers on DS2: Alforja & Aban first at minimum 2, 3 and 6 S beats; at 20, Mondéjar-Guerra 0.45, Wang 0.40, Alforja & Aban 0.37; at 20 without record 232, Alforja & Aban 0.43, Mondéjar-Guerra 0.38. Changes:
* Order of work: B, then G, then A.
* A: every DS2 threshold is reported with and without record 232; thresholds 3 and 6 added. INCART with and without P15.
* C: Figure 5 also shows the Alforja & Aban pairs, and the seed-based per-record differences.
* E: the question is why Alforja & Aban misses the S beats of record 232 when the others find them. Test on the saved DS2 features and a retrained model: which feature group drives the decision there (replace one group by its values from ordinary N or S beats).
* **G. Zhang-style with one estimator (major 7).** All DS2 and SVDB results with the 20 single seeds (mean over seeds): pooled S-F1 with and without 232, protocol effect, all pairs. INCART has only the three-seed ensemble. Conclusions with and without this method.
