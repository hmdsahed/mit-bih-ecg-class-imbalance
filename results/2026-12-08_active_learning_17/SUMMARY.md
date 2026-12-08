# Notebook 17, full run: active learning (run by HMD, 2026-12-08)

**Full mode**: DS2 (22 records, trained on DS1) and LOSO (43 subjects), k = 0/25/50/100, M3_XGB + patient-relative features, labeled beats ×20, seed 42. Each patient's beats are split in time: strategies pick from the first half and are scored on the second half (a 10-beat gap between them).

## 1. Label yield (k = 50)
Labeled S / V / F beats, summed over patients. "Covered" = patients with at least 10 test beats of the class whose chosen beats include at least one.

| Strategy | DS2 S / V / F | DS2 covered S, F | LOSO S / V / F | LOSO covered S, F |
|---|---|---|---|---|
| first | 38 / 61 / 1 | 2/7, 0/1 | 38 / 130 / 9 | 2/12, 1/2 |
| random | 45 / 62 / 10 | 4/7, 1/1 | 61 / 128 / 18 | 7/12, 2/2 |
| uncertainty | 139 / 93 / 38 | 7/7, 1/1 | 170 / 343 / 50 | 10/12, 2/2 |
| rare | 161 / 426 / 5 | 4/7, 1/1 | 315 / 954 / 14 | 7/12, 1/2 |
| diversity | 67 / 140 / 11 | 6/7, 1/1 | 102 / 318 / 29 | 10/12, 2/2 |
| hybrid | 113 / 291 / 9 | 6/7, 1/1 | 219 / 649 / 22 | 10/12, 2/2 |

The first k beats reach S in only 2 of 7 (DS2) and 2 of 12 (LOSO) S patients, and F in none of DS2's. Every other strategy reaches most of them.

## 2. Macro-F1 on the test halves (paired Δ vs first, 95% patient-bootstrap CI)

| | k = 0 | first 25 / 50 / 100 | diversity 25 / 50 / 100 | random 25 / 50 / 100 |
|---|---|---|---|---|
| DS2 | 0.494 | 0.533 / 0.574 / 0.616 | **0.772 / 0.798 / 0.812** | 0.711 / 0.749 / 0.744 |
| LOSO | 0.538 | 0.608 / 0.676 / 0.718 | **0.718 / 0.758 / 0.777** | 0.709 / 0.739 / 0.774 |

- **Diversity beats first at every k on both protocols**, and every CI excludes 0. DS2 Δ: +0.24 [0.02, 0.29] at k = 25, +0.20 [0.02, 0.24] at k = 100. LOSO Δ: +0.11 [0.01, 0.18] at k = 25, +0.06 [0.01, 0.10] at k = 100.
- **With 25 diverse labels you reach about what 100 first beats give** (LOSO 0.718 vs 0.718; DS2 0.772 vs 0.616).
- **S**: diversity raises DS2 S-F1 0.30 → 0.72 at k = 25 (Δ +0.42 [0.05, 0.57]).
- **F**: on 208/213, F-F1 under DS2 goes from 0.00 (first, every k) to 0.53–0.60 (diversity). Under LOSO it goes from 0.41–0.60 to 0.65–0.69.
- **Random comes close** to diversity under LOSO (0.774 vs 0.777 at k = 100) but trails it on DS2. The main gain comes from spreading labels over the recording instead of taking one block. Diversity vs random was not tested formally.
- **"Rare" (most abnormal-looking beats) is the worst.** It labels mostly V beats, which lowers S-F1. Under LOSO it falls below first (Δ −0.07 [−0.12, −0.01] at k = 25).
- **Uncertainty** helps V and F but lowers S. Its macro-F1 gain is not significant.

**For the paper:** the choice of labeled beats matters as much as their number. Label-free diversity sampling (k-means medoids) is a simple, deployable rule that beats first-k labeling on both protocols. Picking the "most abnormal" beats backfires.

Limitations: one selection round, one seed; the pool is the first half of the recording; F rests on 208/213; adapted models reuse the k = 0 T and τ.
