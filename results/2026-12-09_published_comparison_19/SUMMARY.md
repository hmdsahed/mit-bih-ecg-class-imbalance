# Notebook 19: our DS2 results in published metrics (run 2026-12-09, no training)

Reads `results/2026-12-08_ds1_ds2_15/` and `docs/lit_comparison_ds2.csv`. Metric code checked first: it reproduces de Chazal 2006 Table III (S 87.7 / 47.0, V 94.3 / 96.2 with the AAMI V rule) and Mar 2011's κ = 0.754.

| | S Se / +P / F1 | V Se / +P / F1 | j | jκ |
|---|---|---|---|---|
| Ours, DS2 (M3_XGB) | 19.7 / 21.1 / 20.4 | 87.4 / 98.6 / 92.6 (AAMI +P 98.7) | 2.267 | 0.549 |
| Published inter-patient (12 papers + 1 preprint) | S-F1 median 54.5, range 19.9–84.4 | | | |
| Ours, k = 200 labels/record | 86.8 / 60.7 / 71.4 | 98.6 / 84.6 / 91.1 | 3.307 | – |
| de Chazal 2006, 200 labels/record | 87.1 / 50.6 / 64.0 | 89.2 / 94.2 / 91.6 | | |

Sources, caveats and protocol notes: `docs/LIT_COMPARISON_DS2.md`.
