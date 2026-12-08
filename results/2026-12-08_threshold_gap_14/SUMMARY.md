# Notebook 14, full run: threshold gap (run by HMD, 2026-12-08)

**Full mode**, all 4 notebook 06 models, 43 LOSO patients, 2,000 subject-bootstrap reps. All 06 reproduction checks passed exactly (V threshold 43/43 folds, predictions 100 %, macro-F1 = 06 csv).

**Main figure:** `14_threshold_gap.png`

M3_XGB, one-vs-rest F1 pooled over 43 patients, 95% CI:

| Class | Tuned τ (deployable) | Best single τ (oracle) | Best τ per patient (oracle) | AUROC pooled / per-patient median |
|---|---|---|---|---|
| S | 0.203 [0.10, 0.33] | 0.258 | 0.597 [0.41, 0.69] | 0.661 / **0.935** (18 pts) |
| V | 0.852 [0.75, 0.92] | 0.867 | 0.933 [0.88, 0.97] | 0.990 / 0.998 (24 pts) |
| F | 0.026 [0.00, 0.07] | 0.029 | 0.418 [0.08, 0.45] | 0.683 / **0.597** (7 pts) |

- **A better single threshold barely helps.** Gain +0.055 (S), +0.015 (V), +0.003 (F). Multiclass macro-F1: 06 rule 0.507, class-bias offsets tuned on OOF 0.503, oracle global offsets 0.513. The paradox is not a threshold choice.
- **S is a patient-shift (calibration) problem.** Within a patient S ranks well (median AUROC 0.935), but scores are shifted between patients (pooled AUROC 0.661). A per-patient threshold fitted on the first half of the recording lifts second-half S-F1 0.194 → 0.327.
- **F is a separability problem.** Per-patient AUROC 0.597: even within a patient the model barely ranks F above other beats. Split-half per-patient τ: 0.020 → 0.025. The per-patient oracle 0.418 is optimistic (few F beats per patient) and is not achievable in practice.
- **V** is mostly solved; the remaining gap is small and split between per-patient calibration and separability.
- Fits notebook 13: retraining with the patient's own beats (S-F1 0.23 → 0.70, F-F1 0.01 → 0.51 at k = 200) beats threshold-only adaptation, most of all for F, because F needs better features, not a better threshold.
- Exploratory: M2_LogReg with OOF-tuned class offsets reaches macro-F1 0.528 (vs 0.461 with the 06 rule); the 06 rule is not the best decision rule for every model.

Limitations: oracles use test labels (bounds, not results). Per-patient AUROC uses only patients with ≥ 5 beats of the class (F: 7 patients). One-vs-rest F1 lets one beat be flagged as two classes; the multiclass view covers this.
