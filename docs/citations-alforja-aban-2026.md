# Citations to use from Alforja & Aban (2026)

Dec 7, 2026 · HMD · Live doc: https://claude.ai/artifact/UG8w7zKz9XR6ieNCcrdoWh

## Reference

This is the closest prior work to the new paper. Cite it as the baseline the paper extends, not as a competitor.

E. V. Alforja and J. C. Aban, "Timing and context features in machine learning classification of inter-patient ECG heartbeats on the MIT-BIH benchmark," *medRxiv*, posted 6 Oct 2026, doi: [10.64898/2026.10.04.26364683](https://doi.org/10.64898/2026.10.04.26364683). This is already ref [9] in the preprint.

All quotes below are verbatim, with page numbers from the medRxiv PDF. It is not peer-reviewed yet, so check before submission whether a journal version has been published, and cite that version if so.

## Passages to cite

There are ten passages, listed in the order they would appear in the new paper.

| # | Quote (verbatim) | Page / section | Where in our paper | Why |
| --- | --- | --- | --- | --- |
| 1 | "A recurring observation is that supraventricular and fusion beats remain difficult to detect in unseen patients." | p. 2, §1 | Introduction, problem statement | Recent, independent confirmation that low S and F F1 is the open problem. |
| 2 | "the minority classes in MIT-BIH are concentrated in a few recordings, which limits what any single division into training and test data can reveal about generalization" | p. 2, §1 | Introduction; motivation for using LOSO alongside DS1/DS2 | Supports reporting LOSO over all 43 subjects, not only the single DS1→DS2 split. |
| 3 | "record 213 contains 362 of the 388 fusion beats, or 93.3%, and record 232 contains 1,382 of the 1,837 supraventricular beats, or 75.2%." | p. 3, §2.1 | Dataset section, next to our 208/213 F-concentration figures | Shows the same concentration under the DS1/DS2 split; our 91.5% figure covers all 43 subjects. |
| 4 | "the fusion beats in record 213 range in morphology from almost normal to almost identical to its premature ventricular contractions" | p. 3, §2.1 | Rationale for grouping SFV / N-S-V | Supports the claim that F sits on a continuum between N and V. Their source is the MIT-BIH directory, so cite that too. |
| 5 | "Because record 201 is in DS1 and record 202 is in DS2, the division is record disjoint rather than strictly subject disjoint." | p. 3, §2.1 | Methods, evaluation protocol | Justifies merging 201/202 into one subject in our LOSO. |
| 6 | "Four metrics thus identified three different best pipelines." | p. 7, §3.1 | Related work, accuracy paradox | Prior evidence that metric choice changes model rankings. Cite it instead of claiming this as our finding. |
| 7 | "The pipeline with the highest accuracy, Random Forest at S2, detected only 1.4% of S beats and none of the F beats" | p. 15, §4 | Related work, beside our RF result (accuracy 0.92, F1 for F = 0) | Our preprint replicates this under LOSO. Present it as agreement. |
| 8 | "The opposite operating points of the two models therefore arise largely from where their default decisions fall on similar curves, which reflects calibration and class weighting rather than better learned representations." | pp. 11–12, §3 | Motivation for the threshold and calibration component | Their result motivates our tuned vs oracle threshold experiment. They show the effect but do not measure how much of the gap it explains. |
| 9 | "Record 213 supplied 203 of the 207 correct fusion detections made by the CNN, and outside that recording neither final-stage model detected more than 4 of the remaining 26 fusion beats." | p. 15, §4 | Motivation for the patient-adaptive experiment | Shows that F detection in unseen patients rests on one record, which supports adapting to the patient. |
| 10 | "Studies using the MIT-BIH inter-patient division should therefore report record-level detections, record-level uncertainty, and threshold-independent metrics alongside aggregate scores." | p. 17, §5 | Methods, evaluation metrics | Reason for reporting per-record results, bootstrap CIs and AP. Say we follow their recommendation. |

## Gaps they leave open

Their limitations section names three experiments they did not run. Each one maps to a contribution of the new paper. Quote these lines in the Introduction where we state the contributions.

| Their words | Page / section | Our contribution |
| --- | --- | --- |
| "Recomputing the RR features with subject-level normalization, or excluding ectopic intervals from the local median, would provide a direct test." | p. 16, §4.4 | Test subject-level RR normalization and check whether it recovers S beats in record 232. |
| "no decision thresholds were tuned, since tuning them on DS2 would use evaluation labels for model selection." | p. 17, §4.4 | Tune thresholds on inner validation and compare them with an oracle threshold, which measures how much of the gap is miscalibration. |
| "each condition was trained only once with a single seed" | p. 16, §4.4 | Multiple seeds plus a subject-level bootstrap. |

They also explain record 232 on p. 16: "a premature beat no longer appears premature relative to it." Cite that line as the hypothesis our RR-normalization experiment tests.

The patient-adaptive learning curve (LOSO plus k labeled beats) does not appear anywhere in their paper. Cite Kiranyaz et al. (2016) and de Chazal and Reilly (2006) for that, not this paper.

## Cautions when citing

- **Their split is not ours.** They use DS1→DS2 (22 test records). Our preprint uses LOSO over 43 subjects. Don't put their numbers and ours in one table without saying so.
- **Their headline numbers.** Their best macro F1 on DS2 is 0.580 (XGBoost, S4) against our 0.495 (LOSO, XGBoost). Their figure comes from a different split and a 255-sample waveform input, so it doesn't mean their method is better.
- **Don't claim what they showed first.** That metrics rank models differently, and that minority beats sit in a few records, are both in their paper. Present our results as confirming theirs, not as new findings.
- **Credit their record 232 hypothesis.** If subject-level RR normalization works, it confirms their explanation. Word it that way.
- **Quote sparingly.** In the manuscript, paraphrase most of these and keep at most two or three direct quotes. The verbatim text here is for checking accuracy.
