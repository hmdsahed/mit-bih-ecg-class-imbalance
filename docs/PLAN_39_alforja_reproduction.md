# Plan of notebook 39: Alforja and Aban 2026 as a sixth method (exact reproduction)

Fixed on 2026-12-27, after the go/no-go and before any comparison with another method, any per-record score, and any SVDB or INCART score of this method.

**This method was added after the results of the other five methods were known** (notebooks 24 to 37). It was added to answer the question "should we drop our own baseline and add another method that is already strict?" **The result will be reported whichever way it falls**, in the main text, with the same tests as Wang in notebook 36.

## Already known when this plan was written
* E. V. Alforja and J. C. Aban (2026), "Timing and context features in machine learning classification of inter-patient ECG heartbeats on the MIT-BIH benchmark", medRxiv, doi 10.64898/2026.10.04.26364683. Code: github.com/janusaban/interpatient-ecg-classification, MIT licence, commit 0ef10016. Their best stage for S: XGBoost at stage S4 ("ECG+21"), DS2 S Se/+P **15.35/28.31** (S-F1 0.199); F Se/+P 16.49/24.52; macro-F1 0.580 (their notebook 04 outputs).
* **Port:** `src/repro/alforja.py`, a line-by-line port of their notebooks 02, 03 and 04 (nothing of theirs was executed). Beat counts match exactly: DS1 50,992 (N 45,846, S 944, V 3,788, F 414), DS2 49,686 (N 44,241, S 1,837, V 3,220, F 388).
* **Go/no-go on S passed.** With their published choice alpha = 0.85 and their seed 42, our port gives DS2 S Se/+P **15.35/28.69** (282 of 1,837 S beats detected, as theirs; 983 beats called S against their 996), S-F1 0.200 against 0.199.
* Seeds 1 to 8 (same settings, pooled DS2 only) give S Se 15.2 to 15.7 and S +P 27.8 to 29.4, so the published value lies inside the seed spread.
* **F does not match.** Their F Se/+P is 16.5/24.5. We get 8.3/10.6 at seed 42 and F Se 8 to 14 over seeds 1 to 8. With older XGBoost versions at seed 42 we get F Se 15.5 (2.1.4) and 11.3 (1.7.6), and S stays at 15.7 to 15.8. Their README says software versions were not archived. F depends on the XGBoost version; S does not. This study's outcome is S, so the go/no-go stands. The F gap is reported.
* **Their alpha selection re-run here** (same folds, same grid, XGBoost 3.4.1) picks alpha = 1.0, not 0.85. Mean CV macro-F1 is 0.4571 at 1.0 and 0.4547 at 0.85, a near tie. At seed 42, alpha = 1.0 gives DS2 S Se/+P 16.49/28.26.
* All results of notebooks 24 to 37 for the other five methods.

## The method (their code, unchanged)
* **Signal and beats:** lead MLII, band-pass 0.5 to 40 Hz (Butterworth, order 4, zero phase). Beat window of 255 samples around R, z-scored. Standard AAMI labels.
* **Features (S4):** 6 RR features from the previous and next R and the median of the previous 10 RR; 3 rhythm features (mean, SD and CV of the previous 10 RR); 4 morphology-context features against the previous beat and the median of the previous 5 beats; 8 waveform descriptors.
* **Model:** median imputation, then XGBoost with their hyperparameters. Class weights are (n / 4 n_c)^alpha. The decision is the argmax.
* **Already strict:** every choice was made on DS1 (their record-grouped DS1 folds), the RR history is causal, and the labels are standard. So there is **one arm and no protocol effect to test.**

**Alpha:** fixed at **0.85**, their published choice. It was made on DS1 only, so it meets the strict protocol, and it is what the paper reports. Alpha = 1.0, which their procedure picks in our software version, is a planned sensitivity analysis.

## Runs
| Arm | Seeds | Data |
|---|---|---|
| Alforja (alpha 0.85) | XGBoost `random_state` 1 to 20 | trained on DS1, scored on DS2, SVDB, INCART |
| Sensitivity (alpha 1.0) | 1 to 20 | DS2, SVDB |
| Their seed 42 (alpha 0.85) | 42 | DS2 (go/no-go table only) |

* CPU, XGBoost 3.4.1. The number of seeds is final.
* Collapsed seeds use notebook 33's rule (pooled DS2 S-F1 below half the arm's median). Every seed counts.
* SVDB and INCART: the converted records of notebooks 31 and 27 (`src/svdb.py`, `src/incart.py`). Nothing is retrained or tuned there.

## Saved per-beat predictions (same format as notebook 36)
`38_probs_DS2_alforja.parquet`, `38_seeds_SVDB_alforja.parquet`, `38_seeds_INCART_alforja.parquet`: record, sample, y, then `alforja_sNN_{pred,S,V,F}`, plus `pred_Alforja` / `pS_Alforja` (the mean probability over the 20 seeds).

## Primary analysis (planned)
Mean per-record S-F1, argmax rule, crossed t-test over records and seeds (`src/crossed_tests.py`, unchanged). Strict models only, records with S beats (DS2 16, SVDB 73). A pair uses only beats that both methods scored. Other methods' predictions are those of notebook 36 (Mondéjar and Saenz: notebook 31's fixed models; Wang: 20 strict seeds; Zhang-style: 20 seeds; CNN: 10 seeds).

* **Primary family: the 6 pairs of the 4 exact reproductions** (Mondéjar-Guerra, Saenz-Cogollo, Wang, Alforja), on DS2 and on SVDB, with Holm over 6 within each database.
* Three of these pairs are new (Alforja against each of the other three). The other three keep their raw p-values; only their Holm values change. Both are reported.

## Secondary (planned)
1. **Without the CNN** (the CNN moves to the supplement): the 10 pairs of the 5 methods Mondéjar, Saenz, Wang, Alforja and Zhang-style, Holm over 10, on DS2 and SVDB.
2. **All 6 methods:** the 15 pairs, Holm over 15, on DS2 and SVDB (supplement).
3. **Pooled S-F1:** on DS2, DS2 without record 232, SVDB and INCART; the seed spread; the number of collapsed seeds; where the published 0.199 falls among the 20 seeds.
4. **INCART:** Alforja against notebook 27's four models and Wang, using per-patient S-F1 over the patients with S beats. Holm over 5, and over 4 without the CNN. Also leave-one-patient-out pooled S-F1 (P15).
5. **Alpha sensitivity:** alpha = 1.0, with the 3 new primary pairs and the pooled S-F1 on DS2 and SVDB.

## Exploratory (as section 8 of notebook 36)
* Rank intervals with 6 methods and with 5 (without the CNN), plus the pooled and per-record order agreement.
* Exact Wilcoxon on the one-model columns, and CIs of the pooled S-F1.
* Mixed models (detection and false alarms) for the new pairs.
* Figure data with Alforja.

## Wording fixed in advance
* **Exact-reproduction pairs:** "k of 6 pairs of exact reproductions are separated on DS2 and m of 6 on SVDB", whatever k and m are.
* **If Alforja ranks first or last somewhere,** we say so.
* **No protocol effect is claimed or tested for Alforja,** because it is strict by construction.
* The method was added after the other results were known. The paper says so in the methods section.

## Renumbering, 2026-12-27 (after the results; nothing else changed)
This plan was committed as PLAN_38 (efc6ad7). Number 38 was taken on main by another notebook in the meantime, so the plan, notebook and results were renamed to 39. Only the number changed.
