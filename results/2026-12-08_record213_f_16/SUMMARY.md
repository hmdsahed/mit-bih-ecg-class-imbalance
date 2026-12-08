# Notebook 16, full run: why F adaptation fails on record 213 (run by HMD, 2026-12-08)

**Full mode**: M3_XGB, patient-relative features, seeds 42/123/2026, k = 0/25/50/100/200. Every arm is scored on the same test segment of 213: beats 321 onward, 2,929 beats, 325 of them F.

**Record 213's first 200 beats contain only 1 F beat.** The first F beat is beat #111, but F stays sparse at first: the 200 beats starting from it hold 35 F, and only 2 of those are among its first 100.

| Arm (DS1 training) | F labels used | F-AP | F-F1 deployed | F-F1 best threshold |
|---|---|---|---|---|
| raw features, k = 0 | 0 | 0.247 | 0.000 | 0.351 |
| patient-relative, k = 0 | 0 | 0.446 | 0.000 | 0.519 |
| first 200 beats, k = 200 | 1 | 0.364 | 0.000 | 0.536 |
| 200 beats from the first F, k = 200 (upper bound) | 35 | **0.792** | **0.547** | 0.776 |

## Verdicts
- **H1 + H2 supported.** Adaptation fails because the deployable window holds no F examples. With 35 labeled F beats, F-AP rises from 0.36 to 0.79 and F-F1 from 0 to 0.55. One or two F labels (k ≤ 100 from the first F) do nothing. This holds for both training sets.
- **H3: the training set changes the decision, not the ranking.** At k = 0, DS1 never predicts F (F-F1 0.00), while LOSO-42 gets 0.35. F-AP is similar (DS1 0.45, LOSO-42 0.36). With F labels the two training sets are the same (0.55 vs 0.51). This explains most of the gap between notebook 13 (LOSO) and notebook 15 (DS1→DS2) on 213.
- **H4: also a threshold problem.** The best F threshold for this record would give F-F1 0.52–0.54 with no F labels at all, against the deployed 0.00. F ranking is only partly lost (AUROC 0.86–0.94).
- **H5 depends on training.** With DS1 training, 213's F beats split between N (154) and V (171). With LOSO-42 they mostly go to N (212).

**For the paper:** adaptation can only teach the classes that appear in the labeled window. Patients whose rare beats come later need labels chosen from suspicious beats (active learning), or a per-patient F threshold.

Limitations: one record (a case study); the first-F window uses labels to choose its position (an upper bound, not deployable); the best threshold is an oracle; the label-guided arm has many false F (+P 0.36–0.41).
