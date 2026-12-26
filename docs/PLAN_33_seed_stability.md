# Plan of notebook 33: seed stability of Zhang-style CNN and our CNN

Fixed on 2026-12-25, before any of the new models was trained. Answers major comment 2 and minor comment 1 of the practice referee report.

## Already known when this plan was written
Notebook 29: 3 seeds of each arm on two machines. Zhang strict seed 123 fell to S-F1 0.146 on one machine and not on the other. DS2 is therefore not a fresh test set here; the seeds are new, the patients are not.

## Runs
| Arm | Seeds | One seed is |
|---|---|---|
| Zhang original (whole-record RR, random 20% of DS1 beats for validation) | 1 to 20 | 1 model |
| Zhang strict (trailing 5-min RR, 6 held-out DS1 patients for validation) | 1 to 20 | 1 model |
| Our CNN + causal RR | 1 to 10 | 4 models (one per DS1 fold), mean probability |
| Zhang, patient validation only (in-between step) | 1 to 10 | 1 model |

Code and settings are those of notebooks 24 and 27, unchanged. The seeds are new: 42, 123 and 2026 are not reused, because their scores were already seen. CPU, 1 thread per model, float32. Number of seeds is final: none is added after seeing scores.

## Collapsed seeds
* Every seed counts in every main analysis. None is dropped, replaced or retrained, however low its score.
* "Collapsed" is only a label: pooled DS2 S-F1 below half of the median of its arm. We report how many there are.
* One sensitivity analysis leaves collapsed seeds out.
* We also report whether DS1 validation data alone would have warned about them (validation loss and validation S-F1 against DS2 S-F1).
* A run stopped by a computer fault is restarted with the same seed.

## Primary analysis (two tests, Holm-corrected together)
Quantity: S-F1 per record, averaged over the seeds, then over the 16 DS2 records with S beats. Argmax rule.
1. Zhang strict minus Zhang original.
2. Zhang strict minus our CNN.

Test: crossed random-effects t-test (records x seeds, Satterthwaite degrees of freedom). It adds the variance between records and the variance between seeds, so it speaks about new patients and new trainings. In a simulation before this plan (16 records, 10 to 20 seeds) it rejected a true null in 4.6 to 5.4% of cases. The Wilcoxon test on seed averages did so in 7 to 48%, because it ignores that a seed is good or bad on all records at once.

## Secondary (exploratory)
1. Spread of pooled S-F1 over seeds, with and without record 232, and of per-record S-F1.
2. Pooled S-F1 differences with 95% intervals from a bootstrap over records and seeds.
3. Primary tests without record 232, without collapsed seeds, and on per-record PR-AUC (threshold or ranking?).
4. The in-between step: how much of a drop comes from patient validation and how much from causal RR.
5. The paper's design, 3-seed ensembles and Wilcoxon: in how many random draws of 3 seeds would the paper have found p < 0.05?
6. All 6 strict pairs and all 3 protocol effects of the paper with seed variance included for the neural methods (Holm within each family). Mondéjar-Guerra and Saenz-Cogollo have one fixed model each.

## Which CNN weights to use in the paper
Decided by origin, not by score: the 12 saved models of notebook 27 (`cnn_weights/`, seeds 42, 123, 2026). They are the only ones whose weights exist and they already gave the INCART and SVDB results. Notebook 23's weights were never saved. The new seeds only show whether that set is typical (its place among the new seeds and among random 3-seed ensembles).

## Wording fixed in advance
* Primary test 1 significant: "the strict protocol lowers per-record S-F1 of the Zhang-style model, also across training seeds". Not significant: "no protocol effect was shown once training variance is included". The second is not proof of no effect.
* Same logic for test 2.
