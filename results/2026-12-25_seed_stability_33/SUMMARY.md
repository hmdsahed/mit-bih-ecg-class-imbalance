# Notebook 33: seed stability, 2026-12-25/26

90 models trained on CPU: Zhang-style 20 seeds per protocol, our CNN 10 seeds (4 models each), 10 seeds for an in-between step. Plan committed before training (commit `68db3cf`), analysis code before any new score was seen (`3f7f854`). All seeds count, collapsed ones too.

## Main result

| Primary test: mean per-record S-F1, 16 records | A | B | difference [95% CI] | Holm p (2 tests) |
|---|---|---|---|---|
| Zhang-style: strict (A) vs original (B) | 0.20 | 0.34 | -0.14 [-0.24, -0.04] | **0.020** |
| Zhang-style strict (A) vs our CNN (B) | 0.20 | 0.41 | -0.21 [-0.37, -0.04] | **0.020** |

Both hold without record 232 (Holm p 0.036 each). **Neither holds without the collapsed seeds** (-0.08 and -0.14, Holm p 0.18 each). So much of the protocol effect is that training fails more often.

## Spread of pooled S-F1

| | full DS2: median (range) | collapsed | without 232: median (range) |
|---|---|---|---|
| Zhang-style, original | 0.66 (0.15 to 0.74) | 2 of 20 | 0.27 (0.10 to 0.37) |
| Zhang-style, strict | 0.42 (0.01 to 0.76) | **7 of 20** | 0.25 (0.04 to 0.39) |
| Our CNN | 0.57 (0.37 to 0.63) | 0 of 10 | 0.27 (0.21 to 0.32) |

Collapsed = below half of the arm's median, so the cut-off differs between arms (0.33 original, 0.21 strict).

## Exploratory

1. **Threshold, not ranking.** Per-record PR-AUC shows no loss: 0.51 strict vs 0.46 original (p 0.47), 0.51 vs 0.54 for our CNN (p 0.63).
2. **Pooled S-F1 shows no clear effect.** Strict minus original -0.20 [-0.40, 0.04]; without 232 -0.03 [-0.18, 0.07].
3. **"Causal RR caused the drop" is not shown.** Causal RR step -0.10 (p 0.12), patient validation step -0.03 (p 0.63).
4. **Three seeds are too few.** With 3 random seeds per arm, the paper's Wilcoxon test gives p < 0.05 in 61% of draws for the protocol effect and 65% for Zhang-style vs CNN (before Holm). Pooled S-F1 of a strict 3-seed ensemble runs from 0.02 to 0.76.
5. **In the paper's own families of tests** the Zhang-style protocol effect stays (Holm p 0.031, 3 tests; 0.054 without 232), but Zhang-style vs CNN does not (0.097, 6 tests). No other pair is significant. The choice of family matters and must be stated.
6. **DS1 gives little warning.** Validation loss does not predict DS2 S-F1 (Spearman 0.16 strict, 0.01 original). Validation S-F1 is weakly related for strict (0.30 pooled, 0.53 per record).

## CNN weights: use notebook 27's 12 models everywhere

DS2 S-F1 becomes **0.469** (0.274 without 232) instead of 0.510 (0.248). Reason, fixed in the plan: they are the only saved weights, and INCART and SVDB already use them. On full DS2 this set is at the low end of what other seeds give (6% of random new 3-seed ensembles score lower; 95% range 0.43 to 0.64); without 232 it is typical (55% lower). Report the spread next to it.

## Suggested sentences

1. "Across 20 training seeds per protocol, the strict protocol lowered the mean per-record S-F1 of the Zhang-style model from 0.34 to 0.20 (difference -0.14, 95% CI -0.24 to -0.04, Holm p = 0.020, test over records and seeds). Training collapsed in 7 of 20 strict and 2 of 20 original runs; without these runs the difference was -0.08 (p = 0.18)."
2. "Per-record PR-AUC did not differ, so the loss concerns the decision threshold rather than the ranking of beats."
3. Remove "causal RR normalisation caused the drop".

## Limits

* The DS2 patients are not new; only the seeds are. The question was raised after a collapsed seed had been seen.
* The strict arm always validates on the same 6 DS1 patients, so the choice of validation patients is not part of the variance.
* The Zhang-style model is a partial re-implementation (no attention modules). Collapses may not occur in the authors' version.
* The seeds were tested on DS2 only. INCART and SVDB still use 3 seeds.
* Training was stopped twice by a time limit and resumed; models in progress were restarted with the same seed.

Files: `33_seed_spread.pdf/.png` (figure), `33_primary_tests.csv`, `33_seeds.csv`, one CSV per other table, `33_probs_DS2_*.parquet` (per beat). Weights: project files, `seeds_33/models/`.
