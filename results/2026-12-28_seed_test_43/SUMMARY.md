# Notebook 43: seed test checked, joint table (review of draft v29), 2026-12-28

Exploratory; plan `docs/PLAN_43_seed_test_joint_table.md` committed first. No new training of a network.

## 1. The seed test is right on DS2 and SVDB, but too lenient on INCART

True difference set to 0, records and seeds drawn again from our own data (4,000 draws per pair). A valid test rejects 5%.

| Rejects at p < 0.05 | DS2 | SVDB | INCART |
|---|---|---|---|
| 6 primary pairs, mean (range) | 5.3% (4.5 to 6.2) | 5.2% (4.7 to 5.8) | **8.2% (5.6 to 15.6)** |
| All 10 pairs, mean | 5.3% | 5.0% | 6.8% |
| Paired t-test that ignores seeds, 10 pairs (highest) | 6.2% (9.4) | 7.7% (16.8) | 7.7% (15.6) |

* **The primary analysis stands:** 0 of 6 pairs on DS2, 4 of 6 on SVDB.
* INCART has only 19 patients with S beats and very skewed scores, so the *t* distribution fits badly. The plan's alarm limit (7.5%) was for the average pair: the 10 pairs are below it, the 6 primary pairs above.
* **Check added after seeing this:** a bootstrap-*t* p-value (20,000 draws), which does not assume a *t* distribution. DS2 and SVDB: the same pairs. **INCART: no pair is separated.** Alforja & Aban against each other method: raw p 0.016 to 0.033, Holm (4) **0.063**, instead of 0.021. Primary pairs on INCART: 0 of 6 instead of 3.
* **For the paper:** Alforja & Aban has the highest score per patient on INCART, but do not call this lead significant without the caveat. The 3 / 2 / 0 counts in the review's point 5 come from the *t* version. The RR rule against Alforja & Aban on INCART (Holm p 0.043) was not checked again and is as doubtful.

## 2. The test as the code runs it (`src/crossed_tests.py`)

* S-F1 of record r with seed s: `Y_rs = mu + rho_r + sigma_s + eps_rs`, all effects random. Two methods share the records, not the seeds.
* Difference: mean of A minus mean of B over records and seeds.
* `v0 = var_r(d_r) / R`, with `d_r` the difference of the seed means in record r; `v_M = var_s(seed mean) / n_M` for each method M with seeds; `c_M = MS(records x seeds) / (R n_M)`, which `v0` and `v_M` both contain.
* `V = max(v0 + v_A + v_B - c_A - c_B, v0, v_A, v_B)`.
* `t = difference / sqrt(V)`, two-sided; Satterthwaite degrees of freedom `V^2 / (v0^2/(R-1) + v_A^2/(n_A-1) + v_B^2/(n_B-1))`. Between 15.0 and 21.6 on DS2, 58 and 88 on SVDB, 18.0 and 29.1 on INCART.
* The interaction term is left out of the degrees of freedom. Including it changes no p-value by more than 0.000003.
* Three DS2 pairs use the lower limit in V (never SVDB or INCART).
* A method with one model has no seed term; for two such methods this is the paired *t*-test. For Mondéjar-Guerra the result is about this one trained model.
* It assumes independent records (on SVDB the patients are not known) and about normal means.

## 3. Joint table (same models everywhere: 20 seeds, Mondéjar-Guerra one model)

| Set | Method | S-F1 pooled | S-F1 per record | PR-AUC per record | Se % | +P % | False S/h |
|---|---|---|---|---|---|---|---|
| DS2 | Alforja & Aban | 0.20 | 0.39 | 0.69 | 16 | 29 | 3 (64) |
| | Wang | 0.68 | 0.32 | 0.55 | 81 | 58 | 3 (97) |
| | Mondéjar-Guerra | 0.55 | 0.30 | 0.35 | 90 | 40 | 105 (227) |
| | Saenz-Cogollo | 0.64 | 0.19 | 0.26 | 67 | 60 | 24 (73) |
| | Zhang-style | 0.41 | 0.20 | 0.51 | 39 | 55 | 3 (43) |
| | RR rule, t = 0.81 | 0.42 | 0.29 | 0.43 | 95 | 27 | 124 (425) |
| SVDB | Alforja & Aban | 0.41 | 0.45 | 0.69 | 36 | 48 | 7 (122) |
| | Wang | 0.19 | 0.25 | 0.58 | 11 | 64 | 2 (20) |
| | Mondéjar-Guerra | 0.45 | 0.39 | 0.47 | 50 | 41 | 110 (225) |
| | Saenz-Cogollo | 0.20 | 0.19 | 0.38 | 12 | 51 | 18 (37) |
| | Zhang-style | 0.19 | 0.20 | 0.61 | 12 | 57 | 1 (32) |
| | RR rule, t = 0.81 | 0.49 | 0.52 | 0.54 | 62 | 40 | 153 (287) |

Se and +P: pooled counts, mean over seeds. False S/h: median over all records of the seed mean; in brackets all false S labels / all hours. `43_joint_table.csv` also has DS2 without record 232, INCART and the per-record Se. The bracket shows that a few records hold most false labels, also for the methods with a low median.

## 4. Table 7 (INCART), 20 seeds

| Method | Se / +P | S-F1 [95% CI] | No P15 [95% CI] | Macro-F1 (seed range) |
|---|---|---|---|---|
| **Zhang-style** | 42.3 / 32.1 | 0.33 **[0.07, 0.50]** | 0.17 [0.05, 0.29] | **0.56** (0.47 to 0.63) |
| Saenz-Cogollo, now 20 seeds | 21.5 / 20.0 | 0.21 [0.03, 0.43] | 0.27 [0.02, 0.48] | 0.51 |

CI: 10,000 draws of patients and seeds, as for Wang and Alforja & Aban. Their macro-F1 comes out as in the paper (0.58, 0.64).

## 5. The two mismatches

* **8 or 7 false S/h (Alforja & Aban, SVDB).** Median over records of the seed mean: 7.05. Median for each seed, then the mean: 7.5, which rounds to 8. Use one definition everywhere: the first, as S11 does. Then DS2 is Alforja & Aban **3** (draft: 2), Wang 3, Zhang-style 3, Saenz-Cogollo **24** (draft: 21, one forest), Mondéjar-Guerra 105.
* **0.12 or 0.13 (Saenz-Cogollo, INCART per patient).** One saved forest gives 0.119, 20 seeds give 0.127. Use **0.13**.

## 6. The 0.10 margin

**There was no prior or clinical reason for it.** It first appeared on 2026-12-25 (notebook 30) as a round example in a sample-size calculation. Plan 41 fixed it as the equivalence margin before any equivalence was computed, but after all scores were known. The answer on DS2 does not hang on it: no DS2 pair would be equivalent with any margin below 0.14, and 8 of 10 would need more than 0.17. On SVDB the two equivalent pairs (Wang and Zhang-style, Saenz-Cogollo and Zhang-style) need margins of 0.094 and 0.071.
