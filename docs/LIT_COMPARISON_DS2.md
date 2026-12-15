# Published MIT-BIH results vs ours (DS1→DS2), checked against the papers

Dec 9, 2026 · for the literature review and the benchmark table. Machine-readable copy: [`lit_comparison_ds2.csv`](lit_comparison_ds2.csv). Notebook 19 merges it with our own numbers.

**How the numbers were checked.** *Primary* = read from the paper's own table or abstract (table or page given). *Secondary* = the original was behind a publisher block, so the value comes from another paper's comparison table. Check every secondary value against the PDF before submission. F1 in *italics* = we computed it from the paper's Se and +P (the paper did not report it).

## 1. Conventions (read first)

- **Se** = sensitivity (recall), **+P** = positive predictivity (precision), in %. Gross statistics (every beat weighted equally) unless noted.
- **j index** = S Se + S +P + V Se + V +P (as fractions, max 4). **κ** = Cohen's kappa on the 4×4 N/S/V/F confusion matrix. **jκ = κ/2 + j/8** (Mar et al. 2011, Table III). We checked these definitions by reproducing Mar's κ = 0.754 for de Chazal 2006 from its confusion matrix.
- **V +P has two conventions.** The AAMI EC57 rule does not count F beats called V as false positives. De Chazal 2006 uses it: its V +P 96.2% only comes out of its Table V matrix with that rule (94.3% without it). Notebook 19 reports both for us. The difference is tiny for our model (98.6 vs 98.7).
- **Nobody below reports macro-F1.** F is almost never reported. Compare per class.

## 2. Inter-patient, DS1→DS2, no labels from the test patient

| Paper | Method | S Se | S +P | S F1 | V Se | V +P | V F1 | Other | Source |
|---|---|---|---|---|---|---|---|---|---|
| de Chazal 2004 [1] | Linear discriminants, morphology + RR | 75.9 | 38.5 | *51.1* | 77.7 | 81.9 | *79.7* | jκ 0.611 | Abstract; κ, j from [3] Tab. IV |
| Llamedo & Martínez 2011 [2] | LDC, 8 selected features | 77 | 39 | *51.8* | 81ᵃ | 87ᵃ | *83.9* | Acc 93 | Abstract |
| Mar 2011 [3] | MLP, SFFS features (C_SFFS) | 83.2 | 33.5 | *47.8* | 86.8 | 75.9 | *81.0* | F Se 61.1 / +P 16.6; jκ 0.649 | Tab. VIII |
| Lin & Yang 2014 [4] | LDC, normalized RR + wavelet + LP | 81.4 | 31.6 | *45.5* | 86.2 | 73.7 | *79.5* | Acc 90.8 | Tab. 4 |
| Zhang 2014 [5] | OvO SVM, disease-specific features | 79.1 | 36.0 | *49.5* | 85.5 | 92.8 | *89.0* | F Se 93.8 / +P 13.7 | Abstract |
| Garcia 2017 [6] | SVM, temporal VCG + PSO | 62.0 | 53.0 | *57.1* | 87.3 | 59.4 | *70.7* | Acc 92.4 | Tab. 4 (common filter) |
| Mondéjar-Guerra 2019 [7] | Ensemble of SVMs (product rule; RR, wavelets, HOS, own morphology) | 78.1 | 49.7 | *60.7* | 94.7 | 93.9 | *94.3* | Acc 94.5; jκ 0.773; F Se 12.4 / +P 23.6 | Tab. 6 (author manuscript PDF, read 2026-12-10); matches the secondary values |
| Sellami & Hwang 2019 [8] | CNN, 2-beat input (target + previous), batch-weighted loss | 82.04 | 30.44 | *44.4* | 92.05 | 72.13 | *80.9* | Acc 88.34 (gross, 5 classes); F Se 68.3 / +P 26.6 | Tab. 10, matches Tab. 9 confusion matrix (journal PDF, read 2026-12-10). V +P plain; AAMI rule gives 73.0. Li 2022 Tab. 10 copies these values correctly |
| Guo 2019 [12] | DenseNet + GRU, 10-s segments | 62.7 | 61.2 | 61.9 | 91.3 | 88.3 | 89.8 | **Segment-level, not beat-level** | Preprint PDF Tab. 4 (T1), same values as arXiv v1 (checked 2026-12-10). Units are overlapping 10-s segments, one per beat index, labelled by the most frequent non-N annotation (DST1: 50,900 segments, 4,225 SVEB). Not comparable with beat-level S-F1; keep out of the beat-level table. ᵇ |
| Niu 2020 [9] | Symbolic input + multi-perspective CNN | 76.5 | 76.6 | 76.6 | 85.7 | 94.1 | 89.7 | Acc 96.4 | Tab. XI |
| Saenz-Cogollo 2020 [10] | Random forest, 6 features | 78.6 | 68.3 | 73.1 | 87.4 | 94.6 | 90.9 | Acc 96.1 | Tab. 4 |
| Zhang 2021 [11] | Adversarial CNN + RR | 78.8 | 90.8 | 84.4 | 92.5 | 94.3 | 93.4 | Acc 94.7 | Tab. 3–4 |
| Alforja & Aban 2026 [13] (preprint) | XGBoost, timing + context | 15.4 | 28.3 | 19.9 | 96.1 | 94.8 | 95.4 | macro-F1 0.580 | Table 9 and §3, medRxiv PDF (read 2026-12-10). Excluding record 232 raises their S-F1 to 0.383 |
| **Ours, nb 15** (M3_XGB, 3-seed ensemble) | XGBoost, 38 features | **19.7** | **21.1** | **20.4** | **87.4** | **98.6** | **92.6** | jκ 0.549; macro-F1 0.519 | `results/2026-12-08_ds1_ds2_15/` |

ᵃ Llamedo merges V and F into one class (V′) and drops Q. Their 4-class result (S 76.5 / 41.3, V 82.9 / 88.0) appears only in [3] Tab. IV and [9] Tab. XI, so it is secondary.
ᵇ The journal abstract quotes S-F1 61.25 and V-F1 89.75. The arXiv table gives 61.94 for S. Use the journal table once you have the PDF.

**What this shows.** Our S-F1 (0.20) is far below most published values (median 54.5 across the rows with an S-F1, range 45.5–84.4 without the preprint). Only Alforja & Aban 2026 sits near it. Our V is in line with the field. Section 4 lists protocol differences that could explain part of the S gap.

## 3. Patient-adapted: uses labeled beats from the test patient

These use expert labels from each test record, so they are **not** inter-patient results. Compare them with our notebook 15 adaptation rows, not with the main benchmark.

| Paper | Labels per test record | Test beats | S Se | S +P | S F1 | V Se | V +P | V F1 | Source |
|---|---|---|---|---|---|---|---|---|---|
| de Chazal & Reilly 2006 [14] | first 10 beats | DS2 minus those beats | 86.1 | 49.1 | *62.5* | 81.7 | 91.1ᶜ | *86.1* | Tab. III |
| | first 20 | | 88.3 | 50.8 | *64.5* | 83.6 | 92.9 | *88.0* | Tab. III |
| | first 50 | | 87.4 | 49.1 | *62.9* | 86.2 | 93.8 | *89.8* | Tab. III |
| | first 100 | | 87.3 | 48.7 | *62.5* | 87.9 | 94.4 | *91.0* | Tab. III |
| | first 200 | | 87.1 | 50.6 | *64.0* | 89.2 | 94.2 | *91.6* | Tab. III |
| | first 500 | | 87.7 | 47.0 | *61.2* | 94.3 | 96.2 | *95.2* | Tab. III, V; jκ 0.781 |
| Kiranyaz 2016 [15] | first 5 min (+ 245 common beats from records 100–124) | all 44 records minus first 5 min, **not DS2** | 60.3 | 63.5 | *61.9* | 93.9 | 90.6 | *92.2* | Tab. II (dataset 3) |
| | same | records 200–234 (24), **not DS2** | 64.6 | 62.1 | *63.3* | 95.0 | 89.5 | *92.2* | Tab. II (dataset 2) |
| **Ours, nb 15** k = 25 (norm features, ×20) | first 25 | DS2 minus first 210 | **40.0** | **35.7** | **37.7** | 97.9 | 83.3 | 90.0 | `15_adaptation_ds2.csv` |
| **Ours** k = 50 | first 50 | same | **58.9** | **48.4** | **53.1** | 97.8 | 83.2 | 89.9 | |
| **Ours** k = 100 | first 100 | same | **81.6** | **57.6** | **67.5** | 98.2 | 84.1 | 90.6 | |
| **Ours** k = 200 | first 200 | same | **86.8** | **60.7** | **71.4** | 98.6 | 84.6 | 91.1 | |

ᶜ De Chazal 2006 V +P uses the AAMI rule (F called V is not an error). Our adaptation V +P counts it as an error. The difference is under 0.1 points for our primary model. Notebook 19 explains how to get the AAMI version for these rows.

**What this shows.** With 200 labels, our S (86.8 / 60.7) matches de Chazal 2006 Se (87.1) with higher +P (50.6). Our V +P is lower (84.6 vs 94.2) because the patient-relative features raise V false alarms (it is already 82.7 at k = 0 with these features). This is a fair head-to-head: same split, same label budgets, both scored on the rest of each record. Their test segments start right after the labeled beats. Ours start after beat 210 for every k.

## 4. Protocol notes, only where the paper's own text shows them

"Test-patient RR" below means the test record's **unlabeled** RR intervals are used to normalize its features. This leaks no labels and is standard practice going back to [1]. However, it uses information from the whole recording, including future beats, so the method cannot run beat by beat in real time. Our notebook 13/15 patient-relative features use only the first 200 beats.

| Paper | What the methods say | Where |
|---|---|---|
| de Chazal 2004 [1] | "The average RR-interval was the mean of the RR-intervals for a recording". The local average uses "the ten RR-intervals surrounding a heartbeat", which includes future beats. Configuration chosen on DS1 only ("configuration IX was chosen…"). | Methods (RR features); Results |
| Llamedo 2011 [2] | Features selected on DS1 + MIT-BIH-SUP, no DS2. The paper itself warns that "DS2 dataset may not be a good data sample to measure the actual performance of a classifier" (232 and 222 hold most S beats). | §II-H (model selection); Discussion |
| Mar 2011 [3] | Whole procedure on DS1, "reserving the data in DS2 for posterior evaluation". Feature scaling uses DS1 statistics only. Reports 8 configurations on DS2. | §II; Tab. VIII |
| Lin & Yang 2014 [4] | RR features "normalized by the mean value of all RR intervals within the same ECG recording" (test-patient RR). Six feature configurations are reported on the test set, and the paper gives no rule for choosing between them on training data alone. | Methods; Tab. 3–4 |
| Garcia 2017 [6] | The complex-network and SVM-weight PSO steps were tuned on a split of DS1 (DS11/DS12). Three preprocessing options are then evaluated on DS2. The abstract quotes the best one (common filter: S +P 53.0). Without filtering the method gives S 50.8 / 13.0. | Proposed Method Flow; Tab. 4 |
| Guo 2019 [12] | "Training and testing datasets are standardised with a mean of 0 and a standard deviation of 1 separately" (test set uses its own statistics). Segment labels: "the most occurred annotation", N excluded if other classes exist. Stride chosen by SVEB F1 on a 10% class-balanced DS1 subset. Early stopping on "validation loss"; the source of the validation data is not stated. | Preprint PDF §B–C |
| Niu 2020 [9] | RR features "normalized with the mean RR-interval in corresponding ECG recording" (test-patient RR). Hyperparameters were grid-searched on DS1. Fig. 6 also shows the effect of the N weighting factor on DS2; it is used for the "weighted 6%" variant, not the headline row. | Methods (RR embedding); Experiments; Fig. 6 |
| Saenz-Cogollo 2020 [10] | Normalization uses "only … precedent heartbeats" (previous 32, causal). Features and tree count chosen on DS1 with leave-one-patient-out. Code is public. | Methods |
| Zhang 2021 [11] | Pre-RR ratio = pre-RR / "average of all pre-RR intervals of the corresponding recording" (test-patient RR). The adversary predicts subject ID. The text does not say whether DS2 beats enter adversarial training. Validation = random 20% of training beats. | §2–3 |
| de Chazal 2006 [14] | W tuned on DS1 by leave-one-record-out. DS2 used once per N. Uses the **first N beats** (10–500), not 5 minutes. | §IV–V |
| Kiranyaz 2016 [15] | Not the DS1/DS2 split. The 245 common training beats are drawn from records 100–124, and 8 of those are DS2 records, so the all-44 result is not patient-disjoint for them. Results are the average of 10 training runs. | §IV-A |
| Mondéjar 2019 [7] | Lead II only, de Chazal DS1/DS2. RR features normalised by "its mean value within the same ECG record" (test-patient RR); Global-RR = mean pre-RR over the last 20 min. z-score with training statistics. SVM C by 10-fold CV on DS1 (the PDF does not say whether folds are by patient). Table 5 reports 26 feature combinations × 4 rules (single SVM, product, sum, majority) on DS2; the headline (jκ 0.773) is the best of them, with no DS1-only selection rule stated. Table 7 counts 2,050 S beats in DS2 (1,837 in ours). | §2.1, §2.3.5, §2.4, §3, Tab. 5–7 |
| Sellami 2019 [8] | Single lead (MLII), raw 170-sample windows around given R-peak locations, no RR features or RR normalisation. Input length (1, 2 or 3 beats, Tab. 7) and depth (5–11 conv layers, Tab. 8) are compared on DS2, and the reported model (2 beats, 9 layers) is the best of these on DS2; no DS1-only selection is described. 5 classes including Q. | §3, Tab. 7–10 |
| Zhang 2014 | **Methods not checked**: full text blocked (Elsevier). Do not claim anything about its protocol until you read the PDF. | |

**Not supported by what we found:** "many tune on DS2". Mar, Llamedo, de Chazal 2004 and Saenz-Cogollo explicitly keep DS2 out. The safe wording is: *several papers report several configurations on DS2 without a training-only selection rule (Garcia 2017, Lin & Yang 2014, Mondéjar-Guerra 2019, Sellami & Hwang 2019), and several normalize RR intervals with whole-recording statistics of the test patient (de Chazal 2004, Lin & Yang 2014, Mondéjar-Guerra 2019, Niu 2020, Zhang 2021).*

## 5. Independent reproductions

We found **no dedicated replication study** of these DS1→DS2 results. Do not write "rarely reproduce" as a general claim. What exists:

- **Mar 2011** rebuilt de Chazal 2004's feature set with causal features only (set *H*). With LDA it gave S 58.1 / 23.3, V 71.1 / 56.6, against the original 75.9 / 38.5 and 77.7 / 81.9 (Tab. VIII vs Tab. IV). This is a modified re-implementation, not an exact rerun.
- **Llamedo 2011** found that de Chazal 2004's configuration scored lower on DS1 + MIT-BIH-SUP than on DS2. The paper read this as a sign that DS2 may overestimate performance.
- **Niu 2020** re-implemented Kiranyaz 2016's CNN **without** patient-specific beats: S Se fell to 2.6% (26.3% with RR added). This is a different protocol, so it shows what patient labels contribute, not a failed reproduction.
- **Alforja & Aban 2026** independently report S-F1 0.199 with XGBoost on DS2, close to our 0.204.
- **Ours, notebook 24 (2026-12-15)**: Mondéjar-Guerra 2019 (re-implementation of their public code) and Saenz-Cogollo 2020 (re-implementation of their public code) reproduce their DS2 numbers exactly under their own protocol. Zhang 2021 (no code) reaches S-F1 0.73 vs 0.84 reported; de Chazal 2004 (no code, no ecgpuwave) was not reproduced. Under a strict protocol all reproduced methods lose 0.05–0.10 S-F1. See `results/2026-12-15_reproduce_strict_24/SUMMARY.md`.
- Found in Mondéjar's public code: `e` and `j` beats are labelled SVEB (not AAMI), which explains the 2,050 DS2 S beats in their Table 7. Mondéjar's and Saenz-Cogollo's code take RR intervals between consecutive annotations, including non-beat marks.

## 6. Corrections to earlier notes in this project

- De Chazal 2006 adapts with the **first N beats (10–500)**, not "the first 5 minutes". Kiranyaz 2016 uses 5 minutes, but it is **not on DS1/DS2** (see §3).
- The remembered values were close: de Chazal 2006 (N = 500) S 87.7 / 47.0, V 94.3 / 96.2. Kiranyaz 2016 (all 44 records) S 60.3 / 63.5, V 93.9 / 90.6.
- "Mondéjar, Sellami, Niu have much better S": verified for Niu (S-F1 0.766) and Mondéjar (0.607, Tab. 6). **Not true for Sellami**: S-F1 0.444 (Se 82.0, +P 30.4).

## 7. Still to do before submission

1. Get the PDF of [5] ([7], [8] done 2026-12-10; [12] checked in its preprint version: segment-level, kept out) (library access). Fill in S/V Se/+P for [7] and [8], and check the methods of all four for the §4 points.
2. Re-check every number in this file against the PDF page when you write the final table. Note: the de Chazal 2006, Kiranyaz 2016 and Mar 2011 tables were read from images.

## References

1. de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng.* 2004;51(7):1196–1206. doi:10.1109/TBME.2004.827359
2. Llamedo M, Martínez JP. Heartbeat classification using feature selection driven by database generalization criteria. *IEEE Trans Biomed Eng.* 2011;58(3):616–625. doi:10.1109/TBME.2010.2068048
3. Mar T, Zaunseder S, Martínez JP, Llamedo M, Poll R. Optimization of ECG classification by means of feature selection. *IEEE Trans Biomed Eng.* 2011;58(8):2168–2177. doi:10.1109/TBME.2011.2113395
4. Lin CC, Yang CM. Heartbeat classification using normalized RR intervals and morphological features. *Math Probl Eng.* 2014;2014:712474. doi:10.1155/2014/712474
5. Zhang Z, Dong J, Luo X, Choi KS, Wu X. Heartbeat classification using disease-specific feature selection. *Comput Biol Med.* 2014;46:79–89. doi:10.1016/j.compbiomed.2013.11.019
6. Garcia G, Moreira G, Menotti D, Luz E. Inter-patient ECG heartbeat classification with temporal VCG optimized by PSO. *Sci Rep.* 2017;7:10543. doi:10.1038/s41598-017-09837-3
7. Mondéjar-Guerra V, Novo J, Rouco J, Penedo MG, Ortega M. Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers. *Biomed Signal Process Control.* 2019;47:41–48. doi:10.1016/j.bspc.2018.08.007
8. Sellami A, Hwang H. A robust deep convolutional neural network with batch-weighted loss for heartbeat classification. *Expert Syst Appl.* 2019;122:75–84. doi:10.1016/j.eswa.2018.12.037
9. Niu J, Tang Y, Sun Z, Zhang W. Inter-patient ECG classification with symbolic representations and multi-perspective convolutional neural networks. *IEEE J Biomed Health Inform.* 2020;24(5):1321–1332. doi:10.1109/JBHI.2019.2942938
10. Saenz-Cogollo JF, Agelli M. Investigating feature selection and random forests for inter-patient heartbeat classification. *Algorithms.* 2020;13(4):75. doi:10.3390/a13040075
11. Zhang J, Liu A, Liang D, Chen X, Gao M. Interpatient ECG heartbeat classification with an adversarial convolutional neural network. *J Healthc Eng.* 2021;2021:9946596. doi:10.1155/2021/9946596
12. Guo L, Sim G, Matuszewski B. Inter-patient ECG classification with convolutional and recurrent neural networks. *Biocybern Biomed Eng.* 2019;39(3):868–879. doi:10.1016/j.bbe.2019.06.001 (arXiv:1810.04121)
13. Alforja EV, Aban JC. Timing and context features in machine learning classification of inter-patient ECG heartbeats on the MIT-BIH benchmark. *medRxiv* (preprint). 2026. doi:10.64898/2026.10.04.26364683
14. de Chazal P, Reilly RB. A patient-adapting heartbeat classifier using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng.* 2006;53(12):2535–2543. doi:10.1109/TBME.2006.883802
15. Kiranyaz S, Ince T, Gabbouj M. Real-time patient-specific ECG classification by 1-D convolutional neural networks. *IEEE Trans Biomed Eng.* 2016;63(3):664–675. doi:10.1109/TBME.2015.2468589
