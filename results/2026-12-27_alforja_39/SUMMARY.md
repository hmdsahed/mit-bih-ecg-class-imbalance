# Notebook 39: Alforja and Aban 2026 as a sixth method (exact reproduction)

Plan: `docs/PLAN_39_alforja_reproduction.md`, committed after the go/no-go and before any comparison, SVDB or INCART score.
**Added after the other results were known; reported whichever way it fell.** Strict by construction, so there is no protocol effect.

## Go/no-go
* Beat counts equal theirs (DS1 50,992, DS2 49,686).
* Published configuration (alpha 0.85, seed 42): DS2 S Se/+P **15.35/28.69**, against 15.35/28.31 published (S-F1 0.200 vs 0.199). Pass on S.
* F does not match (8.3/10.6 vs 16.5/24.5). F depends on the XGBoost version (F Se 8 to 15 across 3.4.1, 2.1.4 and 1.7.6), while S does not.
* Their alpha selection picks 1.0 in XGBoost 3.4.1 (a near tie). That is the sensitivity analysis.

## Pooled S-F1, 20 seeds (alpha 0.85)
| Set | Mean | Range |
|---|---|---|
| DS2 | 0.203 | 0.198–0.208 (17 of 20 seeds ≥ published 0.199) |
| DS2 without 232 | 0.387 | 0.376–0.398 |
| SVDB | 0.410 | 0.401–0.417 |
| INCART | 0.481 | without P15: 0.268 |

No seed collapsed. The S Se on DS2 is 15.6%, rising to 61% without record 232.

## Primary: 6 pairs of the 4 exact reproductions (crossed t-test, Holm over 6)
* **DS2: 0 of 6 separated.** Alforja's mean per-record S-F1 is 0.393, against Mondéjar 0.302, Saenz 0.204 and Wang 0.320.
* **SVDB: 4 of 6 separated.** The new ones are Alforja > Saenz (+0.256) and Alforja > Wang (+0.208). Alforja vs Mondéjar: +0.069, p 0.10. Alforja's SVDB mean is 0.454, the highest of the six methods.

## Secondary
* **Without the CNN (10 pairs, Holm over 10):** DS2 0 of 10; SVDB 6 of 10.
* **All 15 pairs:** DS2 0 of 15; SVDB 9 of 15.
* **INCART (19 patients):** Alforja beats Mondéjar, Saenz, Wang and Zhang-style (Holm p 0.024 each). Alforja vs CNN: p 0.12.
* **Alpha 1.0:** same conclusions (DS2 0 of 3 new pairs; SVDB 2 of 3; Alforja − Mondéjar p 0.047 raw, 0.093 Holm).

## Exploratory
* **Rank order flips.** DS2 pooled: Alforja is **last** (0.20). Per record: DS2 2nd, SVDB 1st (rank interval [1, 2]).
* **Kendall tau DS2 vs SVDB:** pooled −0.2; mean per-record 0.73 (0.80 without the CNN).
* **Wilcoxon on the paper's models, Holm over 6 exact pairs:** DS2 0, SVDB 4.
* **Mixed models:** Alforja has far fewer false alarms than Mondéjar and Saenz. On SVDB it detects more S beats than Saenz, Wang and Zhang-style.
