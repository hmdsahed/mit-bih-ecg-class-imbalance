# Notebook 18, full run: external validation on INCART (run by HMD, 2026-12-09)

**Full mode**, run on HMD's Mac:
- Two protocols:
  - MIT2INCART: train on all of MIT-BIH, plus k beats of the INCART patient.
  - LOSO_INCART: train on the 31 other INCART patients, plus k beats.
- k = 0/25/50/100. The random strategy is the mean of 4 draws.
- 38 v6 features, plus 36 patient-relative features for the labeling arms.
- M3_XGB, seed 42, `ALIGN_R = True`. 32 patients.

INCART beats after preprocessing: N 153,674, S 1,959, V 20,007, F 219. This matches published counts.

## A. Zero-shot, MIT-BIH → INCART (all beats, 38 features)
- Accuracy 0.895.
- **Macro-F1 0.520 [0.46, 0.59].** MIT-BIH LOSO gave 0.505, so the paradox carries over to a new database.
- S: Se 0.91, +P 0.13, F1 0.23. The model over-calls S: 8,560 N beats are predicted as S.
- V-F1 0.87.
- F-F1 0.03.

## B. Which beats to label (test halves; paired Δ with 95% patient-bootstrap CI)

Macro-F1:

| | k = 0 | first 25 / 50 / 100 | random 25 / 50 / 100 | diversity 25 / 50 / 100 |
|---|---|---|---|---|
| MIT2INCART | 0.493 | 0.498 / 0.501 / 0.506 | 0.541 / 0.563 / 0.582 | **0.572 / 0.610 / 0.621** |
| LOSO_INCART | 0.654 | 0.659 / 0.665 / 0.666 | 0.668 / 0.676 / 0.686 | **0.684 / 0.689 / 0.713** |

- **Diversity − first: the CI excludes 0 at every k on both protocols.**
  - MIT2INCART: +0.075 [0.033, 0.115] at k = 25, +0.115 [0.056, 0.179] at k = 100. Diversity is better in 27/32 patients.
  - LOSO_INCART: +0.025 [0.011, 0.063] at k = 25, +0.047 [0.013, 0.108] at k = 100.
- **Labeling the first k beats barely helps on INCART.** First − none is +0.005 to +0.013, and every CI includes 0. On MIT-BIH, first k did help. INCART patients' early beats are mostly N.
- **Diversity − random** (on MIT-BIH the two were equivalent):
  - MIT2INCART: CI above 0 at every k (+0.031 / +0.046 / +0.039). Most of the gain comes from F.
  - LOSO_INCART: borderline (+0.017 [0.003, 0.057] at k = 25; CIs touch 0 at k = 50 and 100).
- Label yield at k = 100 (MIT2INCART): diversity labels F in 2/2 F patients and V in 23/23 V patients. First labels F in 0/2 and V in 17/23.
- F-F1 under MIT2INCART: first 0.007, diversity 0.22 (k = 100).

## Caveats
- **S rests on one patient.** P15 holds 1,126 of the 1,959 S beats (57%), so pooled S-F1 mostly reflects P15.
- F rests on 2 patients with ≥ 10 test F beats.
- INCART R positions were aligned per record (shift-variant wavelet features, see notebook 18 section 3a).
- One seed.
