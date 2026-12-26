# Plan of notebook 34: second-round practice referee report

Fixed on 2026-12-26, before any model of the seed study was run on SVDB.

## Already known
* DS2: every result of notebook 33, including the crossed test on the six pairs (0 of 6 significant).
* SVDB: every result of notebooks 31 and 32 with the paper's models (5 of 6 pairs; 3 whatever the Zhang-style seed).
* How DS1 validation scores relate to DS2 collapse (summary of notebook 33).

Only the SVDB scores of the new seeds are unseen. Only section A is therefore planned; the rest is exploratory.

## Models and data
Weights in `seeds_33/models`: Zhang-style strict (seeds 1 to 20), our CNN (seeds 1 to 10, mean of 4 fold models), Zhang-style original (seeds 1 to 20). No training, no tuning, no seed left out. Mondéjar-Guerra and Saenz-Cogollo: the fixed models of notebook 31. SVDB conversion, beats scored and argmax rule: exactly as notebook 31. Check before use: the 12 CNN and 3 Zhang-style models of notebook 27 must give the predictions saved by notebook 31.

## A. Planned
**Primary.** SVDB, mean per-record S-F1, 73 records with S beats, 6 pairs of the 4 strict methods, crossed t-test over records and seeds (`src/crossed_tests.py`, unchanged), Holm over 6, 0.05. Reported beside the same test on DS2.

**Secondary, planned.**
1. Where does a change in significance come from? The same six pairs, Holm over 6, on both databases in four steps:
   (a) Wilcoxon, the paper's models; (b) paired t-test, the paper's models: *change of test*; (c) paired t-test on scores averaged over the new seeds, no seed term: *change of models*; (d) crossed t-test: *seed variance added*.
2. Protocol effect of the Zhang-style model on SVDB (strict minus original, 20 seeds each, crossed t-test, one test).
3. The same with the seeds that collapsed on DS2 left out. The label comes from DS2 and the score from SVDB, so the seeds are not selected on the outcome.
4. Crossed test on 1,000 random sets of 16 SVDB records: how many pairs would a DS2-sized SVDB separate?
5. The paper's design (3-seed ensembles, Wilcoxon, Holm over 6) with 1,000 random draws of seeds, on both databases.

## B. Exploratory
1. Share of the DS2 protocol effect that goes with collapsed seeds, with a bootstrap interval; Fisher's exact test on the collapse counts.
2. Collapse defined on DS1 only: validation S-F1 below half of the arm's median (the DS2 rule applied to DS1). How well does it agree with the DS2 label? For the original protocol the validation beats come from the training patients, so a warning is not expected.
3. Exact per-record medians and orders on DS2 and SVDB.
4. Mixed model: is a method-by-record term already in it, and what happens without it?
5. Facts: the concentration experiment of notebook 32; 397 or 398 other beats in record 232.

## Wording fixed in advance
"SVDB separates x of 6 pairs with training variance included, DS2 0 of 6", whatever x is. A pair that loses significance is "not shown", not "equal". If step (b) already loses the DS2 pairs, the loss is put down to the test, not to training variance.
