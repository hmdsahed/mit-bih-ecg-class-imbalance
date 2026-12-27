# Plan of notebook 36: Wang et al. 2020 as a fifth method (faithful reproduction)

Fixed on 2026-12-26, before any Wang model was trained under the strict protocol and before any Wang score on SVDB or INCART existed. Answers major comment 1 of the practice referee report ("too few published methods").

## Already known when this plan was written
* ~~Wang, Zhou, Li, Liu and Chen~~ **Wang, Lu, Yang, Hong and Liu** (2020), PeerJ Comput. Sci. 6:e324 (see correction below). Code: github.com/JackAndCole/Deep-Neural-Network-For-Heartbeat-Classification, MIT licence, commit 45663e9. Reported DS2 S Se/+P 81.37/68.34 (S-F1 0.743).
* **Exact match, go/no-go passed.** Their trained model (`models/model_focalloss.h5`), loaded into our PyTorch port (`src/repro/wang.py`) with our port of their preprocessing, gives on DS2: S Se/+P **81.37/68.34**, confusion matrix row S = 282 / 1494 / 57 / 3. Their cross-entropy model gives 80.72/57.11. So preprocessing, labels, RR features, scaler and network are theirs.
* Training cost: about 5 minutes per model on 1 CPU thread.
* All results of notebooks 24 to 34 for the other four methods.

## The method (their code, unchanged in both protocols)
Channel 0 of each record; median filters 200 and 600 ms; R moved to the local maximum (±50 ms); beat = 90 samples before R and 110 after; 4 RR features (pre, post, pre/post, mean of last 10); RobustScaler fitted on DS1; small CNN + RR, 50 epochs, Adam, batch 512, learning rate × 0.1 every 10 epochs, last epoch kept. AAMI labels with e, j = N (already standard). Their code skips Q beats and the first and last beat of each record; these few beats get no Wang prediction (coverage reported).

## Protocol steps (switched one at a time, cumulative, as notebook 24)
1. **Original.** Pre, post and local RR minus the mean RR of the **whole record** (needs the future of the recording). Focal loss (the paper's choice; the paper compares it with cross-entropy on DS2). DS2 was passed to Keras as validation data; that only logs, so it is dropped.
2. **+ causal RR.** Minus the mean RR of the **trailing 5 minutes** (same window as every other method).
3. **+ loss chosen on DS1.** Focal loss or cross-entropy, chosen by pooled S-F1 on held-out DS1 patients: the 4 DS1 patient folds of notebook 24 (`24_run_summary.json`; fold 0 is the Zhang-style validation set), seeds 1 to 3, causal RR. Ties within 0.01 keep focal loss. If DS1 picks focal loss, step 3 equals step 2.

**Strict = step 3.** No early stopping exists in their code, so no validation set is needed for training.

## Runs
| Arm | Seeds | Data |
|---|---|---|
| DS1 loss choice | 1 to 3 × 4 folds × 2 losses | DS1 only |
| Wang original | 1 to 20 | trained on DS1, scored on DS2 |
| Wang strict | 1 to 20 | trained on DS1, scored on DS2, SVDB, INCART |
| Wang step 2 (only if DS1 picks cross-entropy) | 1 to 20 | DS2 |

CPU, 1 thread per model, float32. Number of seeds is final. Collapsed seeds: same rule as notebook 33 (pooled DS2 S-F1 below half of the arm's median); every seed counts, none is dropped or retrained. SVDB and INCART: conversion, beats and R shifts exactly as notebooks 31 and 27; no retraining, nothing tuned there.

## Saved per-beat predictions (same format as notebooks 33 and 34)
* `36_probs_DS2_wang.parquet`: record, sample, y, then `wang_{original,strict}_sNN_{pred,S,V,F}`.
* `36_seeds_SVDB_wang.parquet`, `36_seeds_INCART_wang.parquet`: same columns, strict arm only.
* Also one-model columns `pred_Wang` / `pS_Wang` (mean probability over the 20 strict seeds) to join notebook 31's table, and rows `method = "Wang"` for notebook 27's INCART table.

## Primary analysis (planned)
Mean per-record S-F1, argmax rule. Crossed t-test over records and seeds (`src/crossed_tests.py`, unchanged). Strict models only.
* **DS2** (16 records with S beats) and **SVDB** (73 records), each: the 4 new pairs, Wang against Mondéjar-Guerra, Saenz-Cogollo, Zhang-style and our CNN. Seeds as notebooks 33/34 (Zhang-style 20, CNN 10; Mondéjar and Saenz one fixed model). Holm over the **10 pairs** of the 5 methods within each database. The raw p-values of the 6 old pairs do not change; only their Holm values do, and both are reported.
* A pair uses only beats that both methods scored.

## Secondary (planned)
1. Wang protocol effect, strict minus original, DS2, crossed t-test (one test). The cumulative steps with pooled S-F1, with and without record 232, as notebook 24.
2. Pooled S-F1 on DS2, without 232, SVDB, INCART; seed spread; number of collapsed seeds.
3. INCART (32 patients): the 4 Wang pairs against notebook 27's models (one column each), per-patient S-F1 over patients with S beats, Holm over 4. Leave-one-patient-out S-F1 as notebook 27 (P15).
4. Reproduced original protocol across 20 seeds against the reported 0.743 (where it falls in the seed spread).

## Exploratory
Wang's place in the per-record and pooled orders (as notebook 34, comment 5); per-record PR-AUC.

## Wording fixed in advance
* Faithful pairs: with Wang there are three pairs of two exact reproductions (Mondéjar–Saenz, Wang–Mondéjar, Wang–Saenz). We report how many are separated on each database, whatever the number.
* Wang protocol effect significant: "the strict protocol lowers per-record S-F1 of a second, exactly reproduced CNN". Not significant: "no protocol effect was shown for Wang"; not "no effect".
* If Wang strict ranks first somewhere, we say so.

## Correction, 2026-12-26 (after the results; the analysis plan above is unchanged)
The co-authors were listed wrongly when this plan was written. The paper's authors are Tao Wang, Changhua Lu, Mei Yang, Feng Hong and Chun Liu: "A hybrid method for heartbeat classification via convolutional neural networks, multilayer perceptrons and focal loss", PeerJ Comput. Sci. 6:e324, doi 10.7717/peerj-cs.324 (checked on PubMed Central, PMC7924512, and in the authors' repository README). Only the names changed; no analysis, run or wording rule did.

