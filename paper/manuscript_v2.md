# The Accuracy Paradox in Inter-Patient ECG Classification: Patient Shift, Not Model Choice, Limits Rare-Beat Detection

**Revised draft v2 (2026-12-09).** Revises the preprint doi:10.20944/preprints202611.2459.v1 with the results of notebooks 06–21. Every number comes from `results/` or `docs/` in this repository. Lines marked **[TODO]** need an author action before submission (see the end of the file).

Haris Md. Sahed ¹, Maorufa Zaman ¹ and Fatih Ozaydin ²,*

¹ Department of Computer Science, University of Aizu, Aizu-Wakamatsu, Fukushima, Japan
² Data Science & AI Major, Tokyo International University, Tokyo, Japan
\* Correspondence: fatih@tiu.ac.jp

---

## Abstract

ECG heartbeat classifiers tested on unseen patients often report high accuracy while missing most rare beats. We study this accuracy paradox on the MIT-BIH Arrhythmia Database (100,693 beats, 43 subjects, AAMI classes N, S, V and F) with feature-based models (38 waveform, wavelet and RR-interval features). We use 43-fold leave-one-subject-out (LOSO) evaluation and the standard DS1→DS2 split, and we validate on a second database, INCART (32 patients). Under LOSO, Random Forest reaches 0.926 accuracy but only 0.487 balanced accuracy and 0.498 macro-F1. XGBoost reaches 0.507 macro-F1. On DS2, XGBoost gives macro-F1 0.519 and supraventricular (S) F1 0.20, close to a recent independent XGBoost result (0.199). We then ask why the F1 is low. Model choice, a better global threshold and label-free feature normalisation do not close the gap. Choosing the better model per subject with an oracle adds only 0.007 V-F1. The best single threshold lifts macro-F1 from 0.507 to 0.513. Label-free feature changes chosen on DS1 alone did not beat the baseline on DS2 (0.505 and 0.478 vs 0.518). The diagnostics point to patient shift. S beats rank well within a patient (median per-patient AUROC 0.935) but not across patients (pooled AUROC 0.661). Fusion (F) beats in records 208 and 213 are found when the model is trained on the same patient (F-AP 0.80–0.93, vs 0.22–0.39 under LOSO), but a cross-patient model barely ranks F beats even within one patient (median per-patient AUROC 0.60). Labelling a few beats of the new patient helps, but which beats are labelled matters as much as how many. With 25 labels per DS2 record, labels spread over the recording give macro-F1 0.772, against 0.533 for the first 25 beats (0.677 vs 0.520 without record 232). The paired 95% CI of the difference excludes 0 at every budget tested, with and without that record. On INCART, the paradox replicates without any INCART training (accuracy 0.895, macro-F1 0.520). Labelling the first k beats adds at most 0.013 macro-F1, while spread-out labels add +0.075 [0.033, 0.115] over first-k at k = 25 and +0.115 [0.056, 0.179] at k = 100. A per-patient mean-RR normalisation raises DS2 S-F1 to 0.58, but it was designed after seeing DS2, and its gain comes from one record (232) that holds 75% of DS2's S beats. We report it only as a sensitivity analysis. In practice, low inter-patient F1 is mainly a patient-shift problem, and a small, spread-out label budget from each new patient is a simple and effective remedy.

**Keywords:** ECG heartbeat classification; MIT-BIH arrhythmia database; INCART; subject-independent evaluation; leave-one-subject-out; accuracy paradox; patient shift; patient adaptation; active learning; XGBoost

---

## 1. Introduction

Electrocardiography (ECG) is one of the most widely used non-invasive methods for monitoring cardiac electrical activity and identifying abnormalities in heart rhythm. Automated heartbeat classification can support clinical decisions by reducing the manual review of long recordings. The MIT-BIH Arrhythmia Database has played a central role in developing and evaluating such methods [1].

Traditional approaches rely on handcrafted features of waveform morphology, signal statistics and heartbeat intervals, combined with classifiers such as support vector machines, decision trees and ensembles. De Chazal et al. showed the value of morphology and RR-interval features for heartbeat classification [2]. Deep learning methods, particularly convolutional neural networks, learn representations directly from the waveform. In both cases, performance depends on the training data and on how the evaluation separates patients.

One challenge is class imbalance. Normal beats far outnumber clinically important abnormal beats, so a classifier can reach high accuracy while missing most rare beats. This is the accuracy paradox [3]. It matters in medical AI because the rare classes are usually the conditions a model is meant to detect. Macro-F1, balanced accuracy and per-class precision and recall are therefore needed alongside accuracy [4]. The same problem appears outside medicine, for example in detecting extreme price movements in high-frequency markets [5] and extreme climate events [6].

A second challenge is variation between patients. When beats are split at random, beats from the same patient appear in training and test sets and the estimate is optimistic. Subject-independent evaluation, such as leave-one-subject-out (LOSO), avoids this leakage. Under subject-independent evaluation, however, published supraventricular (S) and fusion (F) results remain low and vary widely. Alforja and Aban recently observed that "supraventricular and fusion beats remain difficult to detect in unseen patients" [9].

The first version of this work compared Random Forest and XGBoost under LOSO and documented the paradox. This revision asks **why** inter-patient F1 stays low, and **what fixes it**. We separate four candidate explanations: the classifier, the decision threshold, the feature representation and the patient. We then test whether a few labelled beats from the new patient close the gap, and whether it matters which beats are labelled.

The main contributions are:

- **A reproducible baseline under two protocols.** 43-fold LOSO and the standard DS1→DS2 split, with patient-bootstrap confidence intervals. Our DS2 S-F1 (0.204) agrees with an independent XGBoost result (0.199) [9].
- **A diagnosis of the paradox.** Model choice and global thresholds explain almost none of the gap. S beats fail mainly because of patient shift (good ranking within a patient, poor calibration across patients). F beats are hard to separate for a cross-patient model even within one patient.
- **A clean negative result for label-free normalisation.** Feature sets chosen on DS1 only do not beat the baseline on held-out DS2. A per-patient mean-RR feature that does raise DS2 S-F1 is shown to depend on one record.
- **Label choice under a fixed budget.** With the same number of labels per patient, beats spread over the recording beat the first beats of the recording on MIT-BIH (DS2 and LOSO) and on an external database (INCART). The gain comes from spreading the labels, not from the clustering method.

---

## 2. Related Work

### 2.1. Feature-Based Machine Learning for ECG Classification

Feature-based machine learning has been widely investigated for ECG heartbeat classification because it combines relatively simple classifiers with features that describe the morphological and temporal characteristics of cardiac signals. Early work by de Chazal et al. demonstrated the importance of combining ECG morphology with heartbeat interval information, and of evaluating classifiers across different patients [2]. Emanet used the Discrete Wavelet Transform with a Random Forest classifier [7]. Sharma et al. combined extracted time-series features with ensemble methods and class balancing [8]. Alforja and Aban examined RR-interval and context features in inter-patient classification and found that S beats remained difficult for conventional classifiers [9]. Fatimah et al. explored Fourier decomposition [10], and Mirdan reported that patient-independent classification remained challenging despite established classifiers [11].

Several feature-based methods report much higher S-F1 on DS2 than conventional baselines, including linear discriminants with morphology and RR features [2,35], feature selection [36,38], normalised RR intervals [37], and random forests with few selected features [41]. Section 4.5 compares these results with ours and notes protocol differences that the papers themselves report.

### 2.2. Deep Learning and Representation Learning

Deep models learn features directly from the ECG waveform. Residual 1-D CNNs [12], PVC-specific networks [13], lightweight Transformers [14], CNN–BiGRU models with neuro-symbolic arbitration [15] and two-stage hierarchical networks [16] have all been applied to heartbeat classification. Other work adds frequency attention [17], sample generation with attention [18], graph representations [19] or explainability [20].

These models can learn richer representations than handcrafted features. Under inter-patient evaluation, however, class-wise results still show weaker S and F recognition than N and V recognition [12,20]. We therefore ask a narrower question before adding model capacity: does the information needed to detect S and F exist in features from other patients at all? Section 4.6 shows that for F it largely does not, and Section 5.1 shows that four different classifiers on the same features differ by at most 0.06 in macro-F1.

### 2.3. Class Imbalance and Minority-Class Recognition

In MIT-BIH, N beats far outnumber S and F beats, so accuracy can stay high while most rare beats are missed. Data-level methods add minority examples by SMOTE [8,11,21] or by generative models [22,23]. Algorithm-level methods reweight the loss, for example with focal loss [12,24,25] or class-weighted cross-entropy [26]. Even with these methods, F sensitivity can remain low [25].

Both approaches add weight or examples from the **training** patients. They do not add information about the patient being tested. Our results (Section 4.6) suggest that this missing patient information, rather than the number of minority examples, limits S and F detection. For this reason we report class-wise F1, macro-F1 and balanced accuracy alongside accuracy throughout.

### 2.4. Subject-Independent Evaluation and Generalization

When beats from one patient appear in both training and test sets (intra-patient evaluation), results are optimistic. Several studies report a clear drop when moving to inter-patient evaluation [24,27,28]. Methods that target this shift include adversarial training [29], source-free domain adaptation [22] and hierarchical models across databases [30].

Published inter-patient results are not always directly comparable. Patient selection, class mapping, preprocessing, RR normalisation and model-selection rules all differ (Section 4.5). We use two protocols: the de Chazal DS1→DS2 split, for comparison with published work, and LOSO over 43 subjects, which tests every subject once and shows how results vary between patients.

**Patient adaptation.** A second line of work accepts that some labels from the new patient are needed. De Chazal and Reilly combined a global classifier trained on DS1 with a local classifier trained on the first N labelled beats (N = 10 to 500) of each DS2 record [33]. Kiranyaz et al. trained a patient-specific 1-D CNN on common training beats plus the first 5 minutes of each record [34]. Both label the **beginning** of the recording. If a patient's rare beats appear later, these labels contain none of them. Choosing which beats to label, without seeing labels, is the subject of active learning. We test simple label-free selection rules for this purpose (Section 3.11).

### 2.5. Research Gap and Positioning of the Present Study

The reviewed literature shows progress through feature engineering, deep learning and imbalance handling. Three questions remain open.

First, why inter-patient S and F scores stay low. Studies report the gap, but rarely separate the classifier, the threshold, the features and the patient as causes. We test each one with the same features and protocol.

Second, how comparable published DS2 numbers are. Several papers report more than one configuration on DS2 without a rule for choosing among them on training data alone [37,39]. Several normalise RR intervals with whole-recording statistics of the test patient [2,29,37,40]. These choices are legitimate, but they can change S results. We test the same kind of choice on our own pipeline with a pre-registered DS1-only selection rule.

Third, whether patient adaptation should label the first beats of a recording, as in [33,34], or beats chosen from across it. We compare both under a fixed label budget on two databases.

---

## 3. Materials and Methods

### 3.1. Dataset Description

*(Unchanged from v1, including Table 1 and Figure 1.)* 44 records from 43 subjects; paced records 102, 104, 107 and 217 excluded; records 201 and 202 grouped as one subject. After preprocessing, 100,693 beats: N 90,102 (89.48%), S 2,781 (2.76%), V 7,008 (6.96%), F 802 (0.80%).

**External database.** The St Petersburg INCART 12-lead Arrhythmia Database [42], distributed through PhysioNet [32], holds 75 half-hour records from 32 patients, sampled at 257 Hz, with the same AAMI beat labels. Several records come from one patient, so every INCART split is by patient, never by record. After preprocessing it gives N 153,674, S 1,959, V 20,007 and F 219 beats.

### 3.2. ECG Preprocessing

*(Unchanged from v1.)* For INCART we used lead II, the lead closest to MIT-BIH's MLII, resampled from 257 to 360 Hz before the identical band-pass, normalisation and windowing steps. The same code reproduces the MIT-BIH features of record 100 exactly. A 360 → 257 → 360 Hz round trip on record 100 keeps features close to the original (median Spearman correlation 0.992). The db4 detail features are not shift-invariant, and INCART beat positions were not manually corrected. Each INCART record was therefore shifted by its median R-peak offset, one label-free number per record.

### 3.3. Feature Extraction

*(Unchanged from v1: 33 waveform features and 5 RR features, 38 in total. This is feature set **v1**, the baseline of every main result.)*

**Patient-relative features** (adaptation experiments only, Sections 3.10–3.11). For each patient, each of the 33 morphology features is expressed as `(x − median) / IQR` and the 3 absolute RR features as `x / median`, with the median and IQR taken over that patient's **first 200 beats**, without labels. These 36 features are added to the original 38 (74 in total).

**Label-free feature variants tested** (Section 4.7). Six variants were compared with v1:

| Set | Change from v1 |
|---|---|
| v1_noabs | absolute RR features removed |
| v2_median | absolute RR removed; RR divided by the patient's trailing 5-minute **median** RR (causal) |
| v2 | absolute RR removed; RR divided by the patient's trailing 5-minute **mean** RR (causal) |
| v1_P | P-wave features added |
| v1_z | features standardised per patient |
| v1_P_z | both |

### 3.4. Class Distribution and Subject-Level Characteristics

*(Unchanged from v1, Figure 4.)* Add: under the DS1/DS2 split the same concentration appears. Record 232 holds 1,382 of DS2's 1,837 S beats (75%) and record 213 holds 362 of its 388 F beats [9]. In INCART, patient P15 holds 1,126 of 1,959 S beats (57%), and only two patients have at least 10 F beats in their test segment.

### 3.5. Classification Models

Four models were trained on the same features: Random Forest (M1), multinomial logistic regression (M2), XGBoost (M3) and XGBoost on the 33 morphology features only (M4). RF and XGBoost hyperparameters are unchanged from v1. Logistic regression replaces the linear SVM of early runs, whose margins did not give usable probabilities. Logistic regression is deterministic, so its three seeds are identical. M3 (XGBoost, 38 features) is the primary model for all later experiments.

### 3.6. Experimental Protocol

**LOSO (43 folds).** Each subject is held out once. Records 201 and 202 stay together.

*Changed from v1.* Calibration and the V threshold now come from **5-fold subject-grouped inner out-of-fold predictions over all 42 training subjects**, not from one 20% validation split. The inner folds depend only on the outer fold, never on the model seed. Each model is then refitted on the 42 training subjects with seeds 42, 123 and 2026, and the three seeds' probabilities are averaged (the primary prediction). The v1 tables came from a run with a single inner split and a seed-dependent threshold. All tables below were regenerated from the corrected run (config `6d7cdf0a9f`). No beat-level leakage was found: splits are subject-grouped and checked in code, and the imputer, scaler, temperature and threshold are fitted on training subjects only.

**DS1→DS2.** The de Chazal split [2]: train on 22 DS1 records, test on 22 DS2 records. Record 201 is in DS1 and 202 in DS2, so this split is record-disjoint rather than strictly subject-disjoint [9]. Our DS2 class counts (N 44,246, S 1,837, V 3,220, F 388) are within 13 beats of the published counts.

### 3.7. Probability Calibration and V-Class Threshold Selection

*(Unchanged from v1 except that T and τ are fitted on the pooled inner out-of-fold predictions; see 3.6.)* No temperature fit reached its bounds.

### 3.8. Evaluation Metrics

v1 metrics (accuracy, balanced accuracy, macro-F1, weighted-F1, per-class F1) are kept. Added:

- **Sensitivity (Se) and positive predictivity (+P)** per class, for comparison with the literature.
- **Average precision (AP)** per class, a threshold-free measure of ranking.
- **Per-patient AUROC**, for patients with at least 5 beats of the class.
- **Patient-cluster bootstrap 95% CIs.** Patients are resampled with replacement (201 and 202 together). When two arms are compared, the same resamples are used for both, so the difference Δ is paired. A difference is called significant when its 95% CI excludes 0.
- In the adaptation and labelling experiments, macro-F1 averages the classes present in the test beats.

Following Alforja and Aban's recommendation [9], we report per-record results and results with and without the dominant records.

### 3.9. Threshold-Gap Analysis (new)

To test whether the paradox is a threshold choice, we rescored the LOSO predictions (no retraining) with three rules per class: the deployed threshold, the best single threshold (oracle, chosen on test labels) and the best threshold per patient (oracle). The oracles are upper bounds, not results. A deployable variant fits a per-patient threshold on the first half of each recording and scores the second half.

### 3.10. Within-Patient Diagnostics and Patient Adaptation (new)

**Within-patient vs LOSO on 208 and 213.** These two subjects hold 91.5% of F beats. For each, a chronological test block (208: 1,157 beats, 93 F; 213: 1,353 beats, 140 F) was scored by models trained on earlier beats of the same patient (within-patient) and by the LOSO models, with a 10-beat gap. A shuffled-label control checks that within-patient AP is not an artefact. CIs use an episode-cluster bootstrap (1,000 resamples).

**First-k adaptation.** Each held-out patient is split in time: the first 200 beats (calibration window), a 10-beat gap, then the test segment. The model may use the labels of the **first k beats** only (k = 0, 10, 25, 50, 100, 200), added to training with weight ×20 (fixed in advance). Every k is scored on the same test segment. Temperature and τ are reused from k = 0.

### 3.11. Label Selection Under a Fixed Budget (new)

Each patient's beats are split in time: the first half is the **pool**, then a 10-beat gap, then the second half is the **test** set. Each strategy picks k beats from the pool **without using labels**. Only the chosen beats are labelled and added to training (×20, patient-relative features as in 3.10). All strategies are scored on the same test beats.

| Strategy | How the k beats are chosen |
|---|---|
| first | the first k beats (as in [33,34] and Section 3.10) |
| random | k random pool beats |
| uncertainty | smallest margin between the top two class probabilities |
| rare | highest 1 − P(N) |
| diversity | k-means with k clusters on the pool features, the beat nearest each centre |
| hybrid | half rare, half diversity |

k = 0, 25, 50, 100. The design was fixed before the run. Protocols: DS2 (train on DS1, 22 test records) and LOSO (43 subjects). For the diversity vs random test, random is the mean of 5 draws per patient (DS2/LOSO) or 4 draws (INCART).

### 3.12. External Validation on INCART (new)

**Zero-shot.** One model trained on all 43 MIT-BIH subjects (v1 features), tested on every INCART beat.
**Label selection.** The design of 3.11 repeated on INCART's 32 patients under two protocols: MIT2INCART (train on all of MIT-BIH plus the k chosen beats of the INCART patient) and LOSO_INCART (train on the 31 other INCART patients plus k beats). M3, seed 42.

### 3.13. Feature-Set Selection Rule (new)

To test label-free feature changes without using the test set, the rule was fixed before running: run LOSO over the 22 DS1 subjects, pick the set with the highest macro-F1 (ties within 0.005 go to the simpler set), then score that one set once on DS2. LOSO over all 43 subjects is reported as a check.

---

### 3.14. Published Methods Under a Strict Protocol, and Paired Tests (new)

**Re-running published methods.** We re-ran three published DS1→DS2 methods on our DS2 beats: Mondéjar-Guerra 2019 [43] (SVM ensemble, from their public code), Saenz-Cogollo 2020 [41] (random forest, from their public code) and Zhang 2021 [29] (adversarial CNN, our re-implementation). Each was run twice. The **original protocol** follows the paper. The **strict protocol** applies the same rules to every method: every choice (features, configuration, ensemble members, early stopping) is made on DS1 only, by cross-validation over DS1 records; RR intervals are normalised causally (trailing 5-minute mean instead of the whole-recording mean); labels follow the AAMI mapping (e, j → N); validation uses held-out patients, never random beats. A de Chazal 2004 [2] re-implementation without its fiducial-point detector did not reproduce the paper (S-F1 0.02 against 0.51) and is excluded from all claims.

**Statistical analysis.** Beats from one recording are not independent, so all inference treats the DS2 record as the unit. For each pair of methods we report the difference Δ in pooled F1 (per-record confusion counts summed, as in the published tables) with a 95% CI from a paired bootstrap over the 22 DS2 records (10,000 resamples, the same resample for both methods). Differences were tested with the two-sided Wilcoxon signed-rank test on per-record F1, which gives each record one vote (exact p-values; for S-F1, the 16 records with S beats; records where both methods score the same are dropped). To check whether a pooled difference depends on a few records, we also report a paired permutation test of the pooled F1 (20,000 random swaps of the two methods' results within records) and whether Δ keeps its sign when any single record is removed. p-values were Holm-adjusted within each family (protocol effect; methods under the strict protocol), separately per metric and for DS2 with and without record 232.

## 4. Results

### 4.1. Pooled Performance (LOSO)

**Table 2.** Pooled LOSO performance over 100,693 held-out beats (three-seed ensemble; corrected protocol, config `6d7cdf0a9f`). *Replaces v1 Table 2.*

| Model | Accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|
| M1 Random Forest | **0.926** | 0.487 | 0.498 | **0.925** |
| M2 Logistic regression | 0.776 | **0.578** | 0.461 | 0.837 |
| M3 XGBoost | 0.868 | 0.528 | **0.507** | 0.897 |
| M4 XGBoost, morphology only | 0.772 | 0.510 | 0.447 | 0.829 |

Seed-to-seed variation is small: macro-F1 0.496–0.498 for RF and 0.504–0.508 for XGBoost across seeds 42, 123 and 2026.

The paradox is clear. Random Forest has the highest accuracy (0.926) but the lowest balanced accuracy of the four models (0.487), so a ranking by accuracy alone would pick the model that is worst at the rare classes. Figure 5 shows the four metrics per model (`results/2026-12-09_loso_tables_22/22_fig5_pooled.png`). Notebook 22 recomputes these values from the saved predictions and matches the notebook 06 output exactly. **[TODO: add it back from the prediction files if wanted.]**

### 4.2. Class-Wise Performance

**Table 3.** Per-class F1, LOSO, three-seed ensemble. 95% subject-bootstrap CI in brackets. *Replaces v1 Table 3.*

| Class | RF | LogReg | XGBoost | XGBoost-morph |
|---|---|---|---|---|
| N | 0.961 | 0.876 | 0.928 | 0.868 |
| S | 0.155 [0.06, 0.30] | 0.271 [0.14, 0.36] | 0.234 [0.14, 0.35] | 0.256 [0.04, 0.49] |
| V | 0.874 [0.79, 0.93] | 0.653 [0.44, 0.83] | 0.852 [0.75, 0.92] | 0.658 [0.46, 0.81] |
| F | 0.000 | 0.044 | 0.012 | 0.007 |

V is detected well by the tree models. S and F are not. Removing the RR features (M4 vs M3) lowers V-F1 by about 0.2. RF detects no F beat. Even the per-subject oracle choice between RF and XGBoost (notebook 07) adds only 0.007 V-F1, and a realistic selector adds nothing. Model choice is not where the gap lies.

### 4.3. Subject-Level Evaluation

Each of the 43 held-out subjects was scored separately. Balanced accuracy averages recall over the classes present in that subject. Macro-F1 averages F1 over all four classes, with 0 for an undefined F1 (as in v1).

**Table 4.** Subject-level performance, mean (SD) over 43 LOSO folds, three-seed ensemble. *Replaces v1 Table 4.*

| Model | Balanced accuracy | Macro-F1 |
|---|---|---|
| M1 Random Forest | 0.694 (0.238) | **0.436** (0.116) |
| M2 Logistic regression | 0.648 (0.239) | 0.371 (0.139) |
| M3 XGBoost | **0.741** (0.222) | 0.435 (0.137) |
| M4 XGBoost, morphology only | 0.585 (0.249) | 0.336 (0.127) |

Single seeds differ from the ensemble by at most 0.007 (XGBoost balanced accuracy 0.742–0.748, macro-F1 0.434–0.441). XGBoost has the highest subject-level balanced accuracy. RF and XGBoost have the same mean subject-level macro-F1 (0.436 vs 0.435), unlike v1, where XGBoost was ahead. The SDs show large differences between subjects: XGBoost's subject macro-F1 ranges from 0.13 (subject 232) to 0.75 (Figure 6, `results/2026-12-09_loso_tables_22/22_fig6_subject_macro_f1.png`).

### 4.4. Confusion Matrix Analysis

Figure 7 (`results/2026-12-09_loso_tables_22/22_fig7_confusion.png`) gives the row-normalised confusion matrices. The main error for both rare classes is "called N". RF calls 2,200 of 2,781 S beats N and finds 383; XGBoost calls 1,645 N and finds 937. Fusion beats are called N by RF (763 of 802, none correct) and by XGBoost (704 of 802, 35 correct). V is mostly found (RF 5,932, XGBoost 5,869 of 7,008). XGBoost's higher S recall costs N precision: it calls 3,887 N beats S and 4,919 N beats F, against 1,646 and 1,083 for RF. Logistic regression finds the most F beats (292) but calls 11,346 N beats F. On DS2, 385 of 388 F beats are predicted as N, and the main false alarms are N→F (1,392) and N→S (1,245).

### 4.5. DS1→DS2 Benchmark and Comparison with Published Work (new)

**Table 5.** DS1→DS2, XGBoost (M3), three-seed ensemble, all 49,691 DS2 beats. Se and +P in %.

| Macro-F1 [95% CI] | Accuracy | S Se / +P / F1 | V Se / +P / F1 | F F1 |
|---|---|---|---|---|
| 0.519 [0.47, 0.58] | 0.901 | 19.7 / 21.1 / 0.204 | 87.4 / 98.6 / 0.926 | 0.000 |

Other models: RF 0.515, logistic regression 0.486, XGBoost-morph 0.454. Seeds change macro-F1 by at most 0.002 and removing record 202 gives 0.516. The LOSO models of Section 4.1, scored on the same DS2 beats, give 0.531. The split does not explain the low F1.

**Dependence on record 232.** With v1 features the model detects only 3.4% of record 232's S beats. Without record 232, DS2 S-F1 is 0.294 (with it, 0.201; notebook 20, three seeds).

**Table 6.** S and V on DS2: published inter-patient results (no test-patient labels) and ours. F1 in italics was computed from the paper's Se and +P. Rows verified against the paper's own table or abstract only.

| Paper | Method | S Se | S +P | S F1 | V Se | V +P | V F1 |
|---|---|---|---|---|---|---|---|
| de Chazal 2004 [2] | Linear discriminants | 75.9 | 38.5 | *51.1* | 77.7 | 81.9 | *79.7* |
| Llamedo & Martínez 2011 [35] | LDC, 8 features | 77 | 39 | *51.8* | 81ᵃ | 87ᵃ | *83.9* |
| Mar 2011 [36] | MLP, SFFS | 83.2 | 33.5 | *47.8* | 86.8 | 75.9 | *81.0* |
| Lin & Yang 2014 [37] | LDC, normalised RR | 81.4 | 31.6 | *45.5* | 86.2 | 73.7 | *79.5* |
| Zhang 2014 [38] | OvO SVM | 79.1 | 36.0 | *49.5* | 85.5 | 92.8 | *89.0* |
| Garcia 2017 [39] | SVM, VCG + PSO | 62.0 | 53.0 | *57.1* | 87.3 | 59.4 | *70.7* |
| Mondéjar-Guerra 2019 [43] | Ensemble of SVMs | 78.1 | 49.7 | *60.7* | 94.7 | 93.9 | *94.3* |
| Sellami & Hwang 2019 [44] | CNN, 2-beat input, batch-weighted loss | 82.0 | 30.4 | *44.4* | 92.1 | 72.1 | *80.9* |
| Niu 2020 [40] | Multi-perspective CNN | 76.5 | 76.6 | 76.6 | 85.7 | 94.1 | 89.7 |
| Saenz-Cogollo 2020 [41] | Random forest | 78.6 | 68.3 | 73.1 | 87.4 | 94.6 | 90.9 |
| Zhang 2021 [29] | Adversarial CNN + RR | 78.8 | 90.8 | 84.4 | 92.5 | 94.3 | 93.4 |
| Alforja & Aban 2026 [9] (preprint) | XGBoost | 15.4 | 28.3 | 19.9 | 96.1 | 94.8 | 95.4 |
| **This work** | XGBoost, 38 features | **19.7** | **21.1** | **20.4** | **87.4** | **98.6** | **92.6** |

ᵃ V and F merged into one class.

Guo et al. 2019 is left out because it scores overlapping 10-second segments, each labelled by its most frequent non-N beat (50,900 test segments, 4,225 of them SVEB), not individual beats, so its S-F1 is not comparable with beat-level results (checked in the preprint version). The Mondéjar-Guerra 2019 row was read from its own Table 6 (author manuscript), and the Sellami & Hwang 2019 row from its Tables 9–10.

Our V results are in line with the field. Our S-F1 (0.204) is far below most published values: the median S-F1 across the eleven verified peer-reviewed rows of Table 6 is 51.8 (range 44.4–84.4). It agrees with the only other XGBoost result on this split (0.199) [9]. We found no dedicated replication study of these DS2 results, so we make no claim about how often they reproduce.

**Protocol notes from the papers' own text.** These choices are legitimate but can change S results, so we list them for comparability:

- Several normalise RR intervals with **whole-recording statistics of the test patient** (unlabelled): de Chazal 2004 [2], Lin & Yang 2014 [37], Mondéjar-Guerra 2019 [43], Niu 2020 [40], Zhang 2021 [29].
- Some report **several configurations on DS2** without a training-only rule for choosing among them: Lin & Yang 2014 [37] (six configurations), Garcia 2017 [39] (three preprocessing options; without filtering, S +P is 13.0), Mondéjar-Guerra 2019 [43] (26 feature combinations × 4 decision rules reported on DS2; the headline row is the best of these by jκ, while only the SVM penalty C was tuned on DS1), Sellami & Hwang 2019 [44] (three input lengths and four network depths compared on DS2; the 9-layer, 2-beat model is chosen from these DS2 results).
- Others keep DS2 out of all choices: de Chazal 2004 [2], Llamedo 2011 [35], Mar 2011 [36], Saenz-Cogollo 2020 [41] (causal, 32 previous beats).

Section 4.7 shows what one such choice does on our own pipeline.

#### 4.5.1. Published Methods Re-run Under a Strict Protocol (new)

Under their own protocol, the two methods with public code reproduce their papers exactly (Table 6b): Mondéjar-Guerra S-F1 0.607 (reported 0.607) and Saenz-Cogollo 0.730 (reported 0.731, accuracy 0.9614 as reported). Our Zhang 2021 re-implementation reaches 0.729 (reported 0.844). So the gap between these methods and ours is not a coding error in either code base.

**Table 6b.** S-F1 on DS2 of three published methods under their original protocol and under the strict protocol (Section 3.14). Δ = strict − original (original scored with AAMI labels), with 95% record-bootstrap CI. "Records" = DS2 records where strict is better / worse (of the 16 with S beats). p = Wilcoxon signed-rank on per-record F1, Holm-adjusted.

| Method | Reported | Original | Strict | Δ [95% CI], full DS2 | Records | p | Original, no 232 | Strict, no 232 | p, no 232 |
|---|---|---|---|---|---|---|---|---|---|
| Mondéjar-Guerra 2019 | 0.607 | 0.607ᵃ | 0.551 | −0.068 [−0.15, 0.01] | 6 / 10 | 0.15 | 0.289 | 0.189 | 0.11 |
| Saenz-Cogollo 2020 | 0.731 | 0.730 | 0.642 | −0.087 [−0.16, −0.02] | 5 / 6 | 0.64 | 0.318 | 0.204 | 0.70 |
| Zhang 2021 | 0.844 | 0.729 | 0.633 | −0.097 [−0.39, −0.003] | 0 / 10 | 0.006 | 0.351 | 0.083 | 0.012 |
| This work, XGBoost | | | 0.204 | | | | | 0.294 | |

ᵃ With Mondéjar-Guerra's own labels (e, j → S), as in their paper; 0.619 with AAMI labels.

**The strict protocol lowers every method.** Pooled S-F1 drops by 0.07–0.10 on full DS2 and by 0.10–0.27 without record 232, where all three methods fall to 0.08–0.20. For Zhang 2021 the drop is consistent across records (worse on 10 of 10 records that changed; Holm p = 0.006), mostly from causal RR normalisation. For Mondéjar-Guerra and Saenz-Cogollo the S-F1 drop is not consistent across records (p ≥ 0.15): it sits in the larger records. Their macro-F1, however, drops on most records (Saenz-Cogollo: worse on 18 records and better on 3, Δ −0.095 [−0.12, −0.03], p = 0.003; Mondéjar-Guerra: worse on 17 and better on 5, −0.081 [−0.12, −0.02], p = 0.086, and p = 0.038 without 232). The largest single factor for the two feature-based methods is choosing the configuration on DS2 (Mondéjar-Guerra: ensemble members; Saenz-Cogollo: number of features).

**Methods under the same strict protocol.** Per record, the published methods are not clearly better than our XGBoost (Fig. 14). XGBoost's pooled S-F1 is 0.35–0.44 below each of them, but this gap rests on record 232: XGBoost scores 0.07 on 232 against 0.78–0.89, and removing 232 alone reverses the sign of every difference (Fig. 15). On the other 15 records with S beats XGBoost is better on 9 to 13 and worse on 1 to 6. After Holm correction, no pooled difference between XGBoost and a published method is significant on full DS2 (p = 0.12–0.53); without 232, XGBoost is better than Zhang 2021 (Δ −0.211 for Zhang, p = 0.021) and not distinguishable from the other two (p = 0.06 and 0.48). With 22 records and one record holding 75% of S beats, these tests have little power, so "not significant" means "not distinguishable on DS2", not "equivalent".

### 4.6. Why the F1 Is Low: Patient Shift (new)

**Not the threshold.** Table 7 rescores the LOSO XGBoost predictions.

**Table 7.** One-vs-rest F1 under three threshold rules (LOSO, XGBoost, 43 patients). Oracle columns use test labels and are upper bounds.

| Class | Deployed τ | Best single τ (oracle) | Best τ per patient (oracle) | AUROC pooled / per-patient median |
|---|---|---|---|---|
| S | 0.203 [0.10, 0.33] | 0.258 | 0.597 [0.41, 0.69] | 0.661 / **0.935** (18 patients) |
| V | 0.852 [0.75, 0.92] | 0.867 | 0.933 [0.88, 0.97] | 0.990 / 0.998 (24 patients) |
| F | 0.026 [0.00, 0.07] | 0.029 | 0.418 [0.08, 0.45] | 0.683 / **0.597** (7 patients) |

The best single threshold lifts multiclass macro-F1 only from 0.507 to 0.513. The paradox is not a threshold choice.

**S: a calibration shift between patients.** Within a patient, the model ranks S beats well (median per-patient AUROC 0.935). Across patients, the scores are shifted (pooled AUROC 0.661), so no single threshold works for everyone. A per-patient threshold fitted on the first half of each recording raises second-half S-F1 from 0.194 to 0.327, without retraining.

**F: lost separability.** A cross-patient model barely ranks F above other beats even within a patient (median per-patient AUROC 0.60). Per-patient thresholds fitted on the first half do not help (F-F1 0.020 → 0.025). Training on the patient's own beats does (Table 8). The within-patient models find F well. A shuffled-label control stays near the F prevalence (0.08–0.12 on 208, 0.09–0.22 on 213), and every within-patient lower CI bound (≥ 0.735) is above every LOSO point estimate (≤ 0.39).

**Table 8.** Same F test beats, models trained within patient vs LOSO (four models; range shown).

| | Within-patient | LOSO |
|---|---|---|
| F-AP, 208 | 0.87–0.93 | 0.25–0.39 |
| F-AP, 213 | 0.80–0.85 | 0.22–0.35 |
| F-F1 | 0.64–0.91 | 0.00–0.40 |
| Recall at 5 false F per 1,000 non-F beats | 0.44–0.69 | 0.03–0.25 |

Under LOSO, missed F beats are mostly called N (208: 25–82 of 93; 213: 81–139 of 140). To a model that has not seen the patient, that patient's fusion beats look normal. Figure 8 shows the precision–recall curves and P(F) over time.

**Record 213 under DS1 training** is a partial exception. There the F ranking is partly kept, and the best record-specific threshold would give F-F1 0.52–0.54 without any F labels, against 0.00 deployed. So for F, both separability and the decision rule can fail, depending on the training set.

**Figure 8.** `results/2026-12-07_within_patient_208_213_v8/10_within_patient_208_213_diagnostics.png`
**Figure 9.** `results/2026-12-08_threshold_gap_14/14_threshold_gap.png`

### 4.7. Label-Free Feature Changes Do Not Fix It (new)

If patient shift is the cause, normalising features per patient without labels might help. Table 9 tests this with the DS1-only rule of Section 3.13.

**Table 9.** Macro-F1 (XGBoost). The DS1 column chooses; the DS2 column is the held-out test.

| Set | DS1 LOSO (choice) | DS2 (held out) | LOSO-43 |
|---|---|---|---|
| v1 (baseline) | 0.477 | **0.518** | 0.506 |
| v1_noabs | 0.471 | 0.487 | – |
| v2_median | 0.486 ← chosen, study 1 | 0.505 | 0.513 |
| v2 (mean RR) | 0.484 | 0.608 | 0.570 |
| v1_P | 0.481 | 0.523 | – |
| v1_z | 0.500 ← chosen, study 2 | 0.478 | 0.507 |
| v1_P_z | 0.493 | 0.480 | – |

Neither chosen set beats v1 on DS2: v2_median Δ −0.013 [−0.037, 0.000], v1_z Δ −0.040 [−0.135, 0.030]. In study 2, DS2 was seen for v1_P_z in a smoke test (0.471) before the choice; the rule was not changed.

**Sensitivity analysis: the mean-RR set (v2).** v2 raises DS2 macro-F1 to 0.608 and S-F1 from 0.20 to 0.58 (S Se 91%, +P 43%). We report it separately for three reasons. First, it was designed **after** seeing DS2 results, and the DS1 rule does not choose it. Second, its gain sits in record 232: v2 detects 98.3% of 232's S beats, against 3.4% for v1. Without 232, its DS2 S-F1 is 0.21, against 0.29 for v1. Third, the patient-bootstrap CI of its gain includes 0 (DS2 +0.089 [−0.050, 0.189]; LOSO +0.064 [−0.023, 0.141]). In record 232 S is the majority rhythm, so a per-patient median RR is itself an S interval, while the mean is pulled toward the long pauses of that record. DS1 has no record like 232. v2 also costs N sensitivity (0.94 → 0.87 on DS2). This shows how one normalisation choice, made after seeing the test set, can move DS2 S-F1 by almost 0.4. **Figure 13:** `results/2026-12-09_stronger_baseline_20/20_record232_rr.png`.

The same patient-relative features that help under LOSO (+0.047 [0.006, 0.097], notebook 13) do not help on DS2 (0.506 vs 0.519, Δ −0.013 [−0.043, +0.017]). Label-free normalisation does not reliably fix patient shift.

### 4.8. A Few Labels From the New Patient (new)

**First-k labels (LOSO, 43 patients).** Labelling the first k beats of each patient raises macro-F1 from 0.505 to 0.638 at k = 25 and 0.778 at k = 200 (paired Δ +0.272 [0.10, 0.37]). S-F1 rises from 0.23 to 0.70, V-F1 from 0.85 to 0.92 and F-F1 from 0.01 to 0.51. On 208 and 213, F-AP rises from 0.30 to 0.78, close to the within-patient models of Table 8. Figure 10: `results/2026-12-08_patient_adaptation_13/13_learning_curve.png`.

On DS2 the first-k gain is smaller and uncertain: macro-F1 0.520 → 0.654 at k = 200, S-F1 0.21 → 0.71, but the paired CI includes 0 ([−0.028, +0.226]) and F stays near 0. The reason is in record 213: its first 200 beats hold only one F beat. With 35 labelled F beats (a window chosen with labels, so an upper bound), its F-AP rises from 0.36 to 0.79. **First-k labels can only teach the classes that occur early.**

Against de Chazal and Reilly [33] at the same budget (200 labels per DS2 record), our S is 86.8 / 60.7 (Se / +P) against their 87.1 / 50.6. Our V +P is lower (84.6 vs 94.2), because the patient-relative features raise V false alarms.

### 4.9. Which Beats to Label (new)

**Table 10.** Macro-F1 on the test halves. Same patients, same test beats, same label budget.

| Protocol | k = 0 | first 25 / 50 / 100 | random 25 / 50 / 100 | diversity 25 / 50 / 100 |
|---|---|---|---|---|
| DS2 (22 records) | 0.494 | 0.533 / 0.574 / 0.616 | 0.711 / 0.749 / 0.744 | **0.772 / 0.798 / 0.812** |
| LOSO (43 subjects) | 0.538 | 0.608 / 0.676 / 0.718 | 0.709 / 0.739 / 0.774 | **0.718 / 0.758 / 0.777** |

- **Spread-out labels beat the first beats at every budget on both protocols.** Diversity − first: DS2 +0.24 [0.02, 0.29] at k = 25, +0.22 [0.03, 0.26] at k = 50, +0.20 [0.02, 0.24] at k = 100. LOSO +0.11 [0.01, 0.18] at k = 25 and +0.06 [0.01, 0.10] at k = 100. Every CI excludes 0.
- **25 spread-out labels match or beat 100 first labels** (LOSO 0.718 vs 0.718; DS2 0.772 vs 0.616).
- **Why: label yield.** At k = 50, the first beats include an S beat in only 2 of 7 DS2 S patients and 2 of 12 LOSO S patients, and no F beat for DS2's F patient. Diversity reaches 6/7, 10/12 and 1/1.
- **S and F.** On DS2, S-F1 rises from 0.30 (first) to 0.72 (diversity) at k = 25 (Δ +0.42 [0.05, 0.57]). F-F1 on 208/213 rises from 0.00 (first, every k) to 0.53–0.60.
- **Spreading matters, the clustering does not.** Diversity vs the mean of 5 random draws: LOSO Δ −0.003, +0.007 and −0.002 at k = 25, 50 and 100, every CI spanning 0, with diversity better in about half the patients. DS2: +0.028 to +0.039, CI lower bound at or just below 0.
- **Choosing the most abnormal-looking beats backfires.** "Rare" labels mostly V beats and lowers S-F1. Under LOSO it is worse than first at k = 25 (Δ −0.07 [−0.12, −0.01]).

Figure 11: `results/2026-12-10_active_learning_17_v1/17_strategies.png`.

**With and without record 232.** Record 232 holds most of the S beats in these test halves (DS2: 694 of 932; LOSO: 694 of 1,303). Table 10b repeats the comparison without it, using the same cached fits. Random is the mean of 5 draws here (Table 10 shows one draw).

**Table 10b.** Macro-F1 and S-F1 on the test halves, with and without record 232. Δ = diversity − first, paired 95% patient-bootstrap CI.

| Protocol, subset | k | first macro-F1 / S-F1 | random macro-F1 / S-F1 | diversity macro-F1 / S-F1 | Δ macro-F1 | Δ S-F1 |
|---|---|---|---|---|---|---|
| DS2, all 22 | 25 | 0.533 / 0.296 | 0.744 / 0.615 | 0.772 / 0.715 | +0.239 [0.022, 0.290] | +0.419 [0.048, 0.566] |
| | 100 | 0.616 / 0.610 | 0.787 / 0.724 | 0.812 / 0.739 | +0.196 [0.022, 0.235] | +0.129 [0.047, 0.203] |
| DS2, without 232 (21) | 25 | 0.520 / 0.232 | 0.653 / 0.251 | 0.677 / 0.336 | +0.158 [0.015, 0.192] | +0.104 [0.026, 0.169] |
| | 100 | 0.527 / 0.252 | 0.688 / 0.328 | 0.719 / 0.366 | +0.192 [0.016, 0.242] | +0.114 [0.030, 0.229] |
| LOSO, all 43 | 25 | 0.608 / 0.355 | 0.721 / 0.550 | 0.718 / 0.556 | +0.110 [0.010, 0.175] | +0.200 [−0.021, 0.399] |
| | 100 | 0.718 / 0.593 | 0.779 / 0.662 | 0.777 / 0.661 | +0.059 [0.009, 0.100] | +0.069 [−0.046, 0.170] |
| LOSO, without 232 (42) | 25 | 0.598 / 0.312 | 0.665 / 0.329 | 0.659 / 0.318 | +0.060 [0.002, 0.104] | +0.006 [−0.034, 0.056] |
| | 100 | 0.666 / 0.383 | 0.719 / 0.421 | 0.719 / 0.429 | +0.053 [0.001, 0.099] | +0.046 [−0.069, 0.172] |

At k = 0 without 232: DS2 0.517 / 0.231, LOSO 0.552 / 0.257 (macro-F1 / S-F1). k = 50 is in `results/2026-12-10_active_learning_17_v1/17c_with_without_232.csv`.

- **The macro-F1 gain of spread-out labels survives without 232** on both protocols, and every CI still excludes 0 (DS2 +0.16 to +0.19, LOSO +0.05 to +0.06).
- **Without 232, first-k labels barely help on DS2** (macro-F1 0.517 → 0.520–0.527), as on INCART (Section 4.10).
- **The S gain shrinks a lot without 232.** On DS2, S-F1 reaches only 0.34–0.37 (vs 0.72–0.74 with 232), though the gain over first-k still excludes 0. Under LOSO, the S gain is not significant with or without 232. Much of the headline S improvement therefore comes from one record, and S in the other patients remains hard.

### 4.10. External Validation on INCART (new)

**The paradox replicates.** The MIT-BIH model, applied to INCART without any INCART training, reaches 0.895 accuracy but macro-F1 0.520 [0.46, 0.59]. It over-calls S (Se 0.91, +P 0.13, F1 0.23: 8,560 N beats predicted as S). V-F1 is 0.87 and F-F1 0.03.

**Table 11.** INCART, macro-F1 on the test halves (32 patients).

| Protocol | k = 0 | first 25 / 50 / 100 | random 25 / 50 / 100 | diversity 25 / 50 / 100 |
|---|---|---|---|---|
| MIT2INCART | 0.493 | 0.498 / 0.501 / 0.506 | 0.541 / 0.563 / 0.582 | **0.572 / 0.610 / 0.621** |
| LOSO_INCART | 0.654 | 0.659 / 0.665 / 0.666 | 0.668 / 0.676 / 0.686 | **0.684 / 0.689 / 0.713** |

- **First-k labels barely help on INCART** (+0.005 to +0.013 over k = 0, every CI includes 0). INCART patients' early beats are mostly N.
- **Diversity − first excludes 0 at every k on both protocols.** MIT2INCART: +0.075 [0.033, 0.115] at k = 25, +0.115 [0.056, 0.179] at k = 100, better in 27 of 32 patients. LOSO_INCART: +0.025 [0.011, 0.063] at k = 25, +0.047 [0.013, 0.108] at k = 100.
- **Diversity − random** is above 0 on MIT2INCART at every k (+0.031 / +0.046 / +0.039), mainly through F, and borderline on LOSO_INCART. On MIT-BIH the two were equivalent.
- **Label yield at k = 100 (MIT2INCART):** diversity labels F in 2 of 2 F patients and V in 23 of 23 V patients; first labels F in 0 of 2 and V in 17 of 23.

**Per patient, not only pooled.** Because P15 holds 57% of INCART's S beats, pooled S-F1 mostly reflects P15. The macro-F1 gain does not: P15 is already near ceiling at k = 0 (0.986), and its diversity − first difference at k = 100 is 0.002. The mean per-patient diversity − first difference at k = 100 is +0.046 with P15 and +0.047 without (MIT2INCART), and +0.022 in both cases (LOSO_INCART). The largest gains are in P31 (+0.345), P32 (+0.268) and P10 (+0.128). Some patients lose (P02 −0.078, P09 −0.081). Table 12 lists every patient (`results/2026-12-09_incart_18/18B_per_patient.csv`).

Figure 12: `results/2026-12-09_incart_18/18_strategies.png`.

**Table 12.** INCART per patient: test-half beat counts and macro-F1 at k = 0 and with 100 labels (first vs diversity). Δ = diversity − first.

| Patient | S | V | F | MIT2INCART k = 0 | first | diversity | Δ | LOSO_INCART k = 0 | first | diversity | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P01 | 0 | 236 | 0 | 0.963 | 0.972 | 0.976 | +0.004 | 0.879 | 0.879 | 0.879 | 0.000 |
| P02 | 3 | 351 | 19 | 0.630 | 0.608 | 0.531 | −0.078 | 0.473 | 0.474 | 0.532 | +0.058 |
| P03 | 65 | 1 | 0 | 0.771 | 0.777 | 0.787 | +0.009 | 0.876 | 0.876 | 0.876 | 0.000 |
| P04 | 0 | 205 | 0 | 0.993 | 0.994 | 0.995 | +0.002 | 0.996 | 0.996 | 0.998 | +0.001 |
| P05 | 0 | 70 | 0 | 0.909 | 0.917 | 0.950 | +0.033 | 0.875 | 0.895 | 0.942 | +0.047 |
| P06 | 0 | 220 | 0 | 0.990 | 0.990 | 0.997 | +0.007 | 0.995 | 0.994 | 0.995 | +0.001 |
| P07 | 0 | 3 | 0 | 0.999 | 0.999 | 1.000 | +0.001 | 0.999 | 0.999 | 0.999 | 0.000 |
| P08 | 0 | 27 | 0 | 0.878 | 0.890 | 0.916 | +0.026 | 0.987 | 0.979 | 0.981 | +0.001 |
| P09 | 0 | 973 | 0 | 0.786 | 0.865 | 0.784 | −0.081 | 0.999 | 0.999 | 0.999 | 0.000 |
| P10 | 171 | 187 | 1 | 0.439 | 0.417 | 0.545 | +0.128 | 0.636 | 0.643 | 0.697 | +0.054 |
| P11 | 0 | 6 | 0 | 0.453 | 0.461 | 0.679 | +0.218 | 0.675 | 0.690 | 0.785 | +0.095 |
| P12 | 8 | 4 | 0 | 0.822 | 0.836 | 0.798 | −0.038 | 1.000 | 1.000 | 1.000 | 0.000 |
| P13 | 0 | 134 | 0 | 0.998 | 0.998 | 0.999 | +0.001 | 1.000 | 0.996 | 1.000 | +0.004 |
| P14 | 0 | 1458 | 0 | 0.839 | 0.886 | 0.919 | +0.034 | 0.922 | 0.943 | 0.950 | +0.007 |
| P15 | 531 | 0 | 0 | 0.986 | 0.984 | 0.986 | +0.002 | 0.980 | 0.983 | 0.983 | 0.000 |
| P16 | 0 | 837 | 11 | 0.716 | 0.751 | 0.752 | +0.001 | 0.735 | 0.744 | 0.727 | −0.017 |
| P17 | 0 | 411 | 0 | 0.963 | 0.964 | 0.972 | +0.008 | 0.996 | 0.998 | 0.998 | 0.000 |
| P18 | 5 | 2 | 0 | 0.394 | 0.434 | 0.374 | −0.059 | 0.600 | 0.600 | 0.600 | 0.000 |
| P19 | 0 | 1340 | 3 | 0.663 | 0.664 | 0.831 | +0.167 | 0.665 | 0.665 | 0.665 | 0.000 |
| P20 | 1 | 630 | 3 | 0.490 | 0.492 | 0.493 | +0.002 | 0.666 | 0.749 | 0.665 | −0.084 |
| P21 | 2 | 211 | 1 | 0.421 | 0.474 | 0.505 | +0.030 | 0.643 | 0.643 | 0.700 | +0.057 |
| P22 | 0 | 4 | 0 | 0.747 | 0.763 | 0.912 | +0.149 | 0.859 | 0.859 | 0.867 | +0.008 |
| P23 | 0 | 1110 | 0 | 0.999 | 0.999 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| P24 | 27 | 18 | 0 | 0.319 | 0.346 | 0.405 | +0.059 | 0.366 | 0.366 | 0.350 | −0.015 |
| P25 | 0 | 12 | 0 | 0.960 | 0.913 | 1.000 | +0.087 | 0.961 | 0.980 | 1.000 | +0.020 |
| P26 | 1 | 0 | 0 | 0.446 | 0.461 | 0.500 | +0.039 | 0.498 | 0.496 | 0.500 | +0.004 |
| P27 | 0 | 116 | 8 | 0.643 | 0.639 | 0.718 | +0.079 | 0.702 | 0.645 | 0.653 | +0.008 |
| P28 | 6 | 622 | 1 | 0.492 | 0.493 | 0.496 | +0.002 | 0.496 | 0.496 | 0.497 | 0.000 |
| P29 | 1 | 173 | 1 | 0.544 | 0.546 | 0.580 | +0.034 | 0.498 | 0.499 | 0.499 | 0.000 |
| P30 | 35 | 0 | 0 | 0.743 | 0.719 | 0.710 | −0.008 | 0.575 | 0.876 | 0.874 | −0.003 |
| P31 | 32 | 84 | 0 | 0.329 | 0.256 | 0.601 | +0.345 | 0.860 | 0.852 | 0.979 | +0.127 |
| P32 | 0 | 631 | 9 | 0.665 | 0.665 | 0.933 | +0.268 | 0.665 | 0.665 | 0.980 | +0.315 |
| Mean | | | | 0.718 | 0.724 | 0.770 | +0.046 | 0.784 | 0.796 | 0.818 | +0.022 |

---

## 5. Discussion

### 5.1. The Paradox Is Not About the Classifier

v1 framed the result as RF vs XGBoost. With the corrected protocol the paradox is unchanged: the most accurate model (RF, 0.926) has the lowest balanced accuracy (0.487) and detects no F beat. But the choice of model explains little of the gap. The four models differ by at most 0.06 in macro-F1, a per-subject oracle choice adds 0.007 V-F1, and the best single threshold adds 0.006 macro-F1. The same pattern appears on DS2 (0.519) and on a second database (INCART zero-shot, 0.520).

### 5.2. The Paradox Is About Patient Shift

The S and F failures have different causes. For **S**, the model ranks beats well within each patient but its scores are not comparable between patients, a calibration shift. For **F**, a model trained on other patients cannot separate F within a new patient, while a model trained on the same patient can (F-AP 0.80–0.93). In both cases the missing information is the patient's own beats. This is also why oversampling or class weights, which add examples from the **training** patients, have limited effect.

### 5.3. What Works, and What Does Not

Label-free normalisation does not fix the shift reliably. Under a clean DS1-only selection rule, no feature change beat v1 on DS2. Labels from the new patient do work, and the choice of beats matters as much as their number. Labelling the first beats, as in earlier patient-adaptive work [33,34], fails when a patient's rare beats come later: on INCART it adds almost nothing. Spreading the same budget over the recording reaches the rare classes and gives significant macro-F1 gains on MIT-BIH DS2, MIT-BIH LOSO and INCART, also without record 232. The S gain is smaller outside record 232 (DS2 S-F1 0.34–0.37 without it), so S in most patients remains the hardest open problem. Random spread is as good as k-means diversity on MIT-BIH, so the simplest rule is enough there. Diversity has a small edge on INCART, mainly for F. Picking the most abnormal-looking beats backfires, because it over-samples V.

A practical protocol follows: ask an expert to label about 25 beats chosen at random (or by k-means) from the first part of a new patient's recording, add them to training with a high weight, and classify the rest.

### 5.4. Reading Published DS2 Results

Our S-F1 on DS2 is low (0.204) and agrees with an independent XGBoost result (0.199) [9]. Many published values are higher (median about 0.52). Our v2 analysis shows one way a large difference can arise: a reasonable per-patient RR normalisation, chosen after seeing DS2, raises S-F1 by almost 0.4, almost entirely through record 232, which holds 75% of DS2's S beats. We do not claim that any published result was obtained this way. We recommend that DS2 results be reported with and without record 232, with patient-level CIs, and with the rule used to choose the configuration, and paired per-record tests when methods are compared. Re-running three published methods confirms this on their own code: our strict protocol costs each 0.07–0.10 S-F1, and without record 232 all three fall to 0.08–0.20, at or below our XGBoost (0.29) (Section 4.5.1).

### 5.5. Limitations

1. **F rests on very few patients.** Two MIT-BIH subjects (208, 213) hold 91.5% of F beats; on DS2 one record (213) holds 93%; in INCART two patients have enough F beats to test. F results are case studies, not a general result.
2. **S rests on few patients too.** Record 232 holds 75% of DS2's S beats and INCART P15 57% of INCART's. We report per-record and per-patient results to show where gains come from.
3. **INCART is the only second database.** Other populations and devices may behave differently.
4. **Offline features.** `rr_next` and zero-phase filtering use future samples, and the 5-minute RR window and patient-relative features use the start of the recording. The pipeline is retrospective, not strictly real-time.
5. **Expert R-peaks.** All features use annotated beat positions; errors from an automatic detector are not evaluated.
6. **Simplifications in adaptation.** One seed; one selection round; the adapted models reuse the k = 0 temperature and V threshold; the label pool is the first half of the recording.
7. **Calibration on inner models.** Temperature and threshold are fitted on models trained on 80% of the training subjects and applied to the model trained on all of them.
8. **Whole-record signal scaling.** Each record is normalised by its own median and IQR, which uses the test segment in the chronological experiments.
9. **Literature comparison.** Protocol notes are limited to what each paper states.
10. **Re-run methods.** Only three published methods were re-run, one of them (Zhang 2021) from our own re-implementation, which falls short of the reported S-F1 (0.73 vs 0.84). Our de Chazal 2004 re-implementation failed and is not used. With 22 DS2 records the paired tests have low power.

---

## 6. Conclusions

On MIT-BIH, feature-based models evaluated on unseen patients reach high accuracy but low macro-F1, under LOSO (0.507) and DS1→DS2 (0.519), and the same happens on INCART (0.520). The main findings are:

- The paradox is not a model or threshold choice. A per-subject oracle model choice adds 0.007 V-F1, and the best single threshold adds 0.006 macro-F1.
- It is patient shift. S beats rank well within a patient but are miscalibrated across patients. F beats cannot be separated by a model that has not seen the patient.
- Label-free feature normalisation, chosen without the test set, does not fix it. A mean-RR feature that raises DS2 S-F1 to 0.58 depends on one record and was chosen after seeing DS2.
- A small label budget from the new patient does fix much of it, if the labels are spread over the recording. With 25 labels per record, DS2 macro-F1 is 0.772 for spread-out labels and 0.533 for the first beats. The advantage holds on INCART, where first-beat labels give almost no gain.

Future work: causal features for real-time use, automatic R-peak detection, more databases with F beats, and labelling rules that run while the recording is being made.

---

## Figures

| # | Content | File |
|---|---|---|
| 1–4 | Class distribution, example beats, wavelet decomposition, subject-level heatmap | unchanged from v1 |
| 5 | LOSO overall performance by model | `results/2026-12-09_loso_tables_22/22_fig5_pooled.png` |
| 6 | Subject-level macro-F1 | `results/2026-12-09_loso_tables_22/22_fig6_subject_macro_f1.png` |
| 7 | Row-normalised confusion matrices | `results/2026-12-09_loso_tables_22/22_fig7_confusion.png` |
| 8 | Within-patient vs LOSO on 208/213 | `results/2026-12-07_within_patient_208_213_v8/10_within_patient_208_213_diagnostics.png` |
| 9 | Threshold gap | `results/2026-12-08_threshold_gap_14/14_threshold_gap.png` |
| 10 | First-k learning curve (LOSO) | `results/2026-12-08_patient_adaptation_13/13_learning_curve.png` |
| 11 | Label strategies, MIT-BIH | `results/2026-12-10_active_learning_17_v1/17_strategies.png` |
| 12 | Label strategies, INCART | `results/2026-12-09_incart_18/18_strategies.png` |
| 13 | Record 232 RR (v2 sensitivity) | `results/2026-12-09_stronger_baseline_20/20_record232_rr.png` |
| 14 | Per-record S-F1, published methods (original, strict) and ours | `results/2026-12-19_significance_25/25_per_record_S_F1.png` |
| 15 | Paired Δ S-F1 with 95% CI, full DS2 and without 232 | `results/2026-12-19_significance_25/25_delta_S_F1_forest.png` |

## Data and Code Availability

Code, notebooks (06–25) and result files: https://github.com/hmdsahed/mit-bih-ecg-class-imbalance. Run log: `docs/EXPERIMENT_LOG.md`.

---

## References

References 1–32 are unchanged from v1. New references:

33. P. de Chazal and R. B. Reilly, "A patient-adapting heartbeat classifier using ECG morphology and heartbeat interval features," *IEEE Trans. Biomed. Eng.*, vol. 53, no. 12, pp. 2535–2543, 2006, doi: 10.1109/TBME.2006.883802.
34. S. Kiranyaz, T. Ince, and M. Gabbouj, "Real-time patient-specific ECG classification by 1-D convolutional neural networks," *IEEE Trans. Biomed. Eng.*, vol. 63, no. 3, pp. 664–675, 2016, doi: 10.1109/TBME.2015.2468589.
35. M. Llamedo and J. P. Martínez, "Heartbeat classification using feature selection driven by database generalization criteria," *IEEE Trans. Biomed. Eng.*, vol. 58, no. 3, pp. 616–625, 2011, doi: 10.1109/TBME.2010.2068048.
36. T. Mar, S. Zaunseder, J. P. Martínez, M. Llamedo, and R. Poll, "Optimization of ECG classification by means of feature selection," *IEEE Trans. Biomed. Eng.*, vol. 58, no. 8, pp. 2168–2177, 2011, doi: 10.1109/TBME.2011.2113395.
37. C.-C. Lin and C.-M. Yang, "Heartbeat classification using normalized RR intervals and morphological features," *Math. Probl. Eng.*, vol. 2014, Art. no. 712474, 2014, doi: 10.1155/2014/712474.
38. Z. Zhang, J. Dong, X. Luo, K.-S. Choi, and X. Wu, "Heartbeat classification using disease-specific feature selection," *Comput. Biol. Med.*, vol. 46, pp. 79–89, 2014, doi: 10.1016/j.compbiomed.2013.11.019.
39. G. Garcia, G. Moreira, D. Menotti, and E. Luz, "Inter-patient ECG heartbeat classification with temporal VCG optimized by PSO," *Sci. Rep.*, vol. 7, Art. no. 10543, 2017, doi: 10.1038/s41598-017-09837-3.
40. J. Niu, Y. Tang, Z. Sun, and W. Zhang, "Inter-patient ECG classification with symbolic representations and multi-perspective convolutional neural networks," *IEEE J. Biomed. Health Inform.*, vol. 24, no. 5, pp. 1321–1332, 2020, doi: 10.1109/JBHI.2019.2942938.
41. J. F. Saenz-Cogollo and M. Agelli, "Investigating feature selection and random forests for inter-patient heartbeat classification," *Algorithms*, vol. 13, no. 4, p. 75, 2020, doi: 10.3390/a13040075.
42. E. Yakushenko, "St Petersburg INCART 12-lead Arrhythmia Database" (version 1.0.0), PhysioNet, 2008, doi: 10.13026/C2V88N. (PhysioNet's standard citation, already ref [32], is also required by the database page.)

43. V. Mondéjar-Guerra, J. Novo, J. Rouco, M. G. Penedo, and M. Ortega, "Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers," *Biomed. Signal Process. Control*, vol. 47, pp. 41–48, 2019, doi: 10.1016/j.bspc.2018.08.007.
44. A. Sellami and H. Hwang, "A robust deep convolutional neural network with batch-weighted loss for heartbeat classification," *Expert Syst. Appl.*, vol. 122, pp. 75–84, 2019, doi: 10.1016/j.eswa.2018.12.037.

Note: Zhang et al. 2021 (adversarial CNN) is already ref [29].

---

## Author TODO before submission

1. Re-check every Table 6 number against the PDF page (`docs/LIT_COMPARISON_DS2.md` §7).
