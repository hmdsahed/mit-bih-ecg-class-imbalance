# Notebook 38: the four published methods only (without our CNN), 2026-12-27

**Exploratory.** HMD moved our CNN to the supplement after its results were known. Four earlier results are repeated without it; models, tests and random draws are unchanged. Checks: with the CNN, notebook 38 gives the numbers of notebook 36 exactly (ranks, tau, seeds) and those of notebook 32 within simulation error.

## 1. Rank intervals (all seeds; 95% interval, records and seeds resampled)

| Method | Pooled, DS2 | Pooled, SVDB | Mean per record, DS2 | Mean per record, SVDB |
|---|---|---|---|---|
| Wang 2020 | 1 [1, 4] | 3 [2, 4] | 1 [1, 3] | 2 [2, 3] |
| Mondéjar-Guerra 2019 | 3 [1, 4] | **1 [1, 1]** | 2 [1, 3] | **1 [1, 1]** |
| Saenz-Cogollo 2020 | 2 [1, 4] | 2 [2, 4] | 4 [2, 4] | 4 [2, 4] |
| Zhang-style | 4 [1, 4] | 4 [2, 4] | 3 [2, 4] | 3 [2, 4] |

| Kendall's tau, DS2 against SVDB | Point estimate | Median over draws [95% interval] |
|---|---|---|
| Pooled | 0.00 | 0.00 [-1.00, 0.67] |
| Mean per record | 0.67 | 0.67 [0.00, 1.00] |
| Median per record | 0.33 | 0.33 [-0.33, 1.00] |

* Pooled DS2 S-F1 still leaves every rank open (1 to 4). SVDB puts Mondéjar-Guerra first in more than 99% of draws.
* With four methods there are only six pairs, so tau is very rough. The interval for the per-record tau now reaches 0. Do not call this agreement "shown".

## 2. Training-variance figure

`38_seed_spread_four_methods.pdf/.png`. Same colours and order, CNN removed.

## 3. Random sets of SVDB records (1,000 sets; pairs separated of 6, Holm over 6)

| Records | Wilcoxon, paper's models | No pair at all | Records and seeds | No pair at all |
|---|---|---|---|---|
| 16 | **0.7** | 66% | 0.6 | 67% |
| 30 | **1.8** | 22% | 1.6 | 21% |
| 50 | **3.4** | 0% | 2.7 | 0% |
| 73 (all) | **5** | | 3 | |

The old numbers with the CNN (0.9, 2.6, 4.1, 5) are the Wilcoxon column. With seeds, all three pairs separated on 73 records contain Mondéjar-Guerra. Wang, Saenz-Cogollo and Zhang-style stay unseparated from each other.

## 4. One SVDB record holds 75% of the S beats (pooled S-F1, paper's models)

| Records | Mondéjar-Guerra stays first | With one dominant record | Largest change from one record |
|---|---|---|---|
| 16 | 94% | 68% | 0.10, then 0.30 |
| 30 | 99.5% | 65% | 0.06, then 0.31 |
| 50 | 100% | 67% | 0.04, then 0.30 |
| **73 (all)** | **100%** | **67%** | **0.03, then 0.29** |

With the CNN the last row was 54%. **The effect is now smaller**, because the CNN was the close second on SVDB (pooled 0.35 against 0.45; the next method now has 0.20). Even with this large lead, one dominant record puts a wrong method first in one draw out of three.

## Please say in the paper

Our CNN had the highest mean per-record S-F1 on both databases. If it moves to the supplement, the main text should say in one sentence that it was tested, how it did, where to find it, and that the move was made after the results were known. Otherwise a referee can call it selective reporting.
