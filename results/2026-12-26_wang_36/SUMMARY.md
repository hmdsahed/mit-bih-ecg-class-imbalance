# Notebook 36: Wang et al. 2020 as a fifth method, 2026-12-26

CPU, 4 cores. Plan committed first (`4a44f7e`), analysis code tested on random stand-in data only (`f2e8288`), then trained. 84 small CNNs: 24 for the DS1 loss choice, 60 for DS2 (3 arms x 20 seeds).

## Exact reproduction (go/no-go, passed)
The authors' trained model (`model_focalloss.h5`, commit 45663e9), run through our PyTorch port of their code: DS2 S Se/+P **81.37/68.34**, exactly the paper. Retrained from scratch (original protocol, 20 seeds): pooled S-F1 0.71 ± 0.05 (0.61 to 0.80); 7 of 20 seeds reach the reported 0.743. So the port trains like theirs; their published model is a good seed.

## Protocol steps (mean of 20 seeds, pooled DS2 S-F1; without 232 in brackets)
| Step | S Se/+P | S-F1 |
|---|---|---|
| Reported | 81.4/68.3 | 0.743 |
| Original (whole-record RR, focal loss) | 79.3/64.8 | 0.710 (0.294) |
| + causal RR | 78.0/59.1 | 0.671 (0.257) |
| + loss chosen on DS1 = cross-entropy (**strict**) | 81.0/58.4 | **0.678 (0.248)** |

DS1 chose cross-entropy (held-out DS1 S-F1 0.302 vs 0.282). No seed collapsed in any arm (Zhang-style: 7 of 20).
**Protocol effect, per-record S-F1 (planned): -0.004 [-0.033, 0.025], p 0.76. Not shown.** The pooled drop (-0.03) comes from record 232.

## Primary: Wang against the four other strict methods (crossed t-test, Holm over 10 pairs)
| Pair (mean per-record S-F1) | DS2 diff | DS2 Holm p | SVDB diff | SVDB Holm p |
|---|---|---|---|---|
| Wang − Mondéjar | +0.02 | 1.00 | **-0.14** | **0.003** |
| Wang − Saenz | +0.12 | 1.00 | +0.05 | 0.62 |
| Wang − Zhang-style | +0.12 | 0.39 | +0.04 | 0.62 |
| Wang − CNN | -0.09 | 1.00 | **-0.15** | **< 0.001** |

* **DS2: 0 of 10 pairs separated. SVDB: 6 of 10.** Same pattern as notebook 34 (0 of 6 against 4 of 6).
* **Pairs of two exact reproductions: DS2 0 of 3, SVDB 2 of 3** (Mondéjar above Saenz and above Wang).
* The 6 old pairs: raw p unchanged; Holm over 10 instead of 6 changes none of the SVDB decisions.

## SVDB and INCART (strict, mean of 20 seeds)
| | DS2 | DS2 without 232 | SVDB | INCART | INCART without P15 |
|---|---|---|---|---|---|
| Wang pooled S-F1 | 0.678 | 0.248 | **0.190** | 0.475 | 0.169 |

* Wang ranks **1st on DS2 pooled** but **4th of 5 on SVDB** (0.19, like Saenz 0.21 and Zhang-style 0.15). Per record it is 2nd on DS2, 3rd on SVDB. One more method whose DS2 ranking does not transfer.
* INCART: pooled 0.475 (1st, CNN 0.435), but 0.17 without P15. No INCART pair significant (19 patients with S beats, Holm over 4).

## Section 8: five-method results for the manuscript (all exploratory, asked for after the results)
Old rows reproduce notebooks 29, 32 (DS2 exact; SVDB within 0.002 log OR, beat set of notebooks 34/35) and 35. "Paper's models": Wang = mean-probability ensemble of its 20 strict seeds (pooled DS2 0.702, SVDB 0.177, INCART 0.533).

**Rank intervals** (records and seeds resampled; Saenz = 20 forest seeds of notebook 35). `36_rank_intervals_5.csv/.png`
| Strict method | DS2 pooled | SVDB pooled | DS2 mean per record | SVDB mean per record |
|---|---|---|---|---|
| Wang | 1 [1, 5] | 4 [3, 5] | 2 [1, 4] | 3 [3, 4] |
| Mondéjar | 3 [1, 5] | 1 [1, 2] | 3 [1, 4] | 2 [1, 2] |
| Saenz | 2 [1, 5] | 3 [3, 5] | 5 [3, 5] | 5 [3, 5] |
| Zhang-style | 5 [1, 5] | 5 [3, 5] | 4 [3, 5] | 4 [3, 5] |
| CNN | 4 [1, 5] | 2 [1, 2] | 1 [1, 3] | 1 [1, 2] |

Kendall tau DS2 vs SVDB: pooled 0.0 [-0.6, 0.6]; mean per record 0.8 (over draws 0.6 [0.2, 1.0]); median per record 0.4 [-0.2, 1.0].

**Wilcoxon, paper's models, Holm over 10** (`36_wilcoxon_10_pairs.csv`): DS2 1 of 10 (Zhang-style < CNN, 0.031), without 232 1, SVDB 8 of 10. Wang on SVDB: below Mondéjar (0.015) and CNN (< 0.001), above Zhang-style (0.007), not different from Saenz. Wang on DS2: no pair (Wang > Zhang-style raw 0.008, Holm 0.069). Wang protocol (ensembles): p 0.57, without 232 0.55.

**Wang CIs** (`36_wang_confidence_intervals.csv`): pooled S-F1 DS2 0.678 [0.07, 0.89], without 232 0.248 [0.03, 0.47], SVDB 0.190 [0.12, 0.28], INCART 0.475 [0.08, 0.70], INCART without P15 0.169 [0.04, 0.28]. Protocol, pooled: -0.032 [-0.105, 0.030]; without 232 -0.046 [-0.112, 0.026]; per record without 232: -0.005, p 0.71.

**Mixed models** (`36_mixed_model.csv`, Holm over 10): DS2: Wang raises fewer false S alarms than Mondéjar (OR 0.02, Holm 0.002) and Saenz (0.07, 0.025); no detection difference survives Holm. SVDB: Wang detects fewer S beats than Mondéjar and CNN and more than Zhang-style, and raises fewer false alarms than Mondéjar, Saenz and CNN (all Holm < 0.001). Wang protocol: no effect on detection or false alarms.

**INCART per patient** (`36_incart_patients_wilcoxon.csv`): no Wang pair differs on S-F1. Wang detects fewer S beats than Mondéjar and CNN (Holm 0.011, 0.009) and raises fewer false alarms than all but Zhang-style.

**Figures with Wang:** `36_fig5_two_estimates_with_wang` (+ `36_fig5_data_with_wang.csv`; Holm over 4 protocol rows and 14 method pairs: no old decision changes), `36_seed_spread_with_wang` (+ `36_seed_spread_pooled.csv`, `36_seed_spread_records.csv`), `36_incart_leave_one_patient_out_with_wang` (+ csv; Wang loses 0.31 without P15, at most 0.035 without any other patient).

## Files
`36_probs_DS2_wang.parquet`, `36_seeds_SVDB_wang.parquet`, `36_seeds_INCART_wang.parquet` (per beat, format of notebooks 33/34; `pred_Wang`/`pS_Wang` = mean of the 20 strict seeds), `36_ten_pairs.csv`, `36_incart_pairs.csv`, `36_steps.csv`, `36_seeds_DS2.csv`, `36_protocol_effect.csv`, `36_five_methods.csv`, `36_loss_choice_DS1.csv`, `36_authors_model_DS2.csv`, `36_wang.png/.pdf`. Weights: `data/wang36/runs` (not in git; 60 x 130 kB).

Coverage: Wang's code gives no prediction for the first and last beat of a record. That loses 1 S beat on DS2 and 1 on SVDB; pairs use beats both methods scored.
