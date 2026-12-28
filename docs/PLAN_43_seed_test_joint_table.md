# Plan 43: seed test written out and checked, one joint table (review of draft v29)

Written on 2026-12-28, before any number below was computed. Exploratory; no result of the paper is chosen again.

## A. Seed test (`src/crossed_tests.crossed_t`, unchanged)
1. Write out the model, the variance estimate and the degrees of freedom exactly as in the code.
2. False-positive rate on our own data. For each pair, shift one method so that the mean difference is exactly 0. Then draw records and seeds with replacement (4,000 times) and run the test. A valid test rejects in about 5% of draws at p < 0.05. DS2, SVDB and INCART, the 6 primary and all 10 pairs. The plain paired t-test on seed means is run on the same draws for comparison.
3. The code leaves the interaction term out of the degrees of freedom. Repeat every test with it included and compare the p-values.
4. **Rule:** if the test rejects in more than 7.5% of draws for the average pair of a database, we report it as a problem before anything else.

## B. Joint table
Five methods and the RR rule (t = 0.81), strict protocol, own decision, the same models in every column: 20 single seeds, mean over seeds (Mondéjar-Guerra has one model). DS2, DS2 without record 232, SVDB, INCART. Columns: pooled S-F1, mean per-record S-F1, mean per-record PR-AUC, pooled sensitivity and positive predictivity, false S labels per hour (median over records of the seed mean, and all false S labels / all hours).

## C. INCART
Zhang-style: the 20 saved models (notebook 33) give all four classes. Saenz-Cogollo: 20 forests. Pooled S-F1 with 95% interval (10,000 draws of patients and seeds, as for Wang 2020 and Alforja & Aban), macro-F1 (mean over seeds). Check: the S decisions must equal those of notebook 42, and the macro-F1 of Wang 2020 and Alforja & Aban must equal the paper's (0.58, 0.64).

## D. Two mismatches in the draft
False S labels per hour of Alforja & Aban on SVDB (8 or 7), and the lowest per-patient score on INCART (0.12 or 0.13): find the two definitions.
