# Notebook 29: referee checks, 2026-12-25

All 8 methods reproduce the S-F1 printed in the paper. These checks were planned after the main results were known, so report them as sensitivity analyses.

## Holds

* **Record 202** (same person as 201 in DS1). Without it S-F1 moves by about 0.03 at most: Mondéjar 0.62 / 0.58 (original / strict), Saenz 0.75 / 0.65, Zhang 0.74 / 0.65, CNN 0.53, XGBoost 0.19. Zhang's protocol effect stays significant (Holm p 0.012), and Zhang vs CNN stays the only significant pair among the six in table 5.
* **Holm without XGBoost.** Full DS2: Zhang vs CNN (0.014) and now also Mondéjar vs Zhang (0.038). Without 232: Zhang vs CNN (0.021). Saenz vs CNN without 232 has raw p 0.012, Holm 0.062. "Only pairs with Zhang strict are significant" still holds.
* **PR-AUC without 232 is low for everyone**: 0.48 to 0.76 becomes 0.08 to 0.29 for the published methods, 0.44 becomes 0.36 for the CNN. Part of this is the lower share of S beats (3.7% to 0.9%). XGBoost goes the other way (0.16 to 0.35).

## Changes or weakens a claim

1. **Zhang's results depend on the training run.** Same code and seeds on Colab: strict S-F1 0.736 instead of 0.633, original 0.739 instead of 0.729, so the pooled protocol drop is 0.003 instead of 0.097. In the paper's run one seed collapsed (seed 123: 0.146). Per record the drop is still there (11 of 12 records, Holm p 0.028; without 232 0.041). **Zhang vs CNN is no longer significant** (Holm p 0.28 with 10 pairs, 0.14 with 6).
2. **Zhang's drop is mostly the threshold, not the ranking.** Best possible S-F1 with one threshold: 0.742 original, 0.736 strict (without 232: 0.377 and 0.325, against 0.083 at the threshold used). Per-record PR-AUC does not differ significantly.
3. **Method differences look different with PR-AUC.** Zhang vs CNN: not significant (p 0.24). Saenz strict is below the CNN (Holm p 0.046; without 232 0.062). Mondéjar's protocol drop is significant per record only without 232 (0.040), while its pooled PR-AUC on full DS2 goes up (0.48 to 0.60).
4. **False S alarms do separate the methods.** Median per hour over 22 records, strict: Mondéjar 105, Saenz 21, CNN 11, Zhang 0, XGBoost 21. The strict protocol gives more false alarms for Mondéjar (Holm p 0.002) and Saenz (0.035), fewer for Zhang (0.023). So "no significant difference between methods" is true for per-record S-F1 only.
5. **Permutation test on pooled S-F1**: nothing on full DS2; without 232 Mondéjar (Holm p 0.019) and Saenz (0.035) drop, Zhang does not (0.26). The opposite of Wilcoxon, because Wilcoxon gives each of the S records one vote, while the pooled score is ruled by large records and by false alarms anywhere. Mondéjar's drop is mostly extra false alarms (1,271 to 2,156). Saenz's is mostly 76 S beats lost in record 222. Zhang's S-F1 is lower in 9 of 9 records, but it has far fewer false alarms (484 to 120), and one large record can flip the pooled difference. Report both tests.
6. **XGBoost is not DS1-only.** Its features and settings were copied from notebook 06, a study over all 43 subjects, DS2 patients included. The fit, temperature and V threshold are clean. Reword "settings fixed before DS2 was used", or call XGBoost a reference that does not meet rule 1.
7. **The CNN has a smaller version of this.** Its "no absolute RR" and "divide by mean RR" inputs come from notebook 20, which explored them on DS1 to DS2. The argmax rule was made primary after the DS1-tuned threshold did poorly on DS2 (notebook 23).
8. **Beats without a prediction** (Zhang 16, CNN 7; none is an S beat) were left out, not counted as errors as the text says. The effect is negligible; correct the sentence. The same paragraph says no patient is in both DS1 and DS2; records 201 and 202 are the exception.
9. **CNN spread**: 12 single models give DS2 S-F1 0.11 to 0.69 (mean 0.39, SD 0.19).

## INCART with 12 saved CNN models

The 12 models were trained again and give exactly notebook 27's predictions (100% of 175,841 beats), so its INCART numbers stand: S-F1 0.435 [0.07, 0.70], 0.202 without patient P15. Single models: 0.14 to 0.51 (mean 0.35, SD 0.09); without P15 0.06 to 0.22.

These are not the models behind the paper's DS2 score of 0.510 (notebook 23, weights never saved). The INCART models score 0.469 on DS2, so say in the paper that the INCART row comes from a retraining. The new weights are in the project files, `referee_29/cnn_weights/`.

## Files

`29_scores_DS2.parquet` (per-beat S scores of all methods; made by `python -m src.repro.scores` with xgboost 3.4.1), `29_cnn_INCART.parquet`, `29_cnn_retrained_DS2.parquet`, `29_fig5_two_estimates.pdf/.png`, and one CSV per table.
