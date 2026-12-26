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

## Files
`36_probs_DS2_wang.parquet`, `36_seeds_SVDB_wang.parquet`, `36_seeds_INCART_wang.parquet` (per beat, format of notebooks 33/34; `pred_Wang`/`pS_Wang` = mean of the 20 strict seeds), `36_ten_pairs.csv`, `36_incart_pairs.csv`, `36_steps.csv`, `36_seeds_DS2.csv`, `36_protocol_effect.csv`, `36_five_methods.csv`, `36_loss_choice_DS1.csv`, `36_authors_model_DS2.csv`, `36_wang.png/.pdf`. Weights: `data/wang36/runs` (not in git; 60 x 130 kB).

Coverage: Wang's code gives no prediction for the first and last beat of a record. That loses 1 S beat on DS2 and 1 on SVDB; pairs use beats both methods scored.
