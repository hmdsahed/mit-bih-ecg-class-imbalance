# Plan of notebook 35: third practice reviewer report (draft v9)

Fixed on 2026-12-26. **Everything here is exploratory**: the main results on DS2, INCART and SVDB were known. New numbers are only the forest seeds of Saenz-Cogollo, the INCART tests and the ranking intervals. No neural network is trained.

Common rules: strict models unless stated. "Seeds" = 20 Zhang-style, 10 CNN and 20 forest seeds; Mondéjar-Guerra has no training randomness. No seed is left out. Tests over records and seeds: `src/crossed_tests.py`, unchanged. Holm within each table block (6 pairs, or 3 without the CNN).

1. **Zhang-style, 20 seeds as the main result (major 2).** Se, +P, S-F1, V-F1, macro-F1, false S alarms per hour, per-record S-F1, both protocols, with and without record 232: mean, SD, range over seeds. Check the claim -0.27 against -0.03, and how unusual the paper's three-seed drop is among 3-seed ensembles drawn from the new seeds.
2. **Protocol effect by factor (major 6).** Cumulative steps saved by notebook 24 (Mondéjar-Guerra: labels, causal RR, ensemble choice; Saenz-Cogollo: number of features) and notebook 33 (Zhang-style: patient validation, causal RR). Per step: pooled S-F1, mean per-record S-F1, sensitivity, false alarms. The steps were switched on in one order only, so a step's size can depend on that order.
3. **Records with few S beats (major 7).** (a) only records with at least 8, 20 or 30 S beats; (b) all records, weight min(n, 20) or sqrt(n), exact or 100,000-draw sign-flip test on the weighted mean of seed-averaged differences. Next to them: per-record sensitivity (records with S beats) and log(1 + false alarms per hour) (all records), crossed test.
4. **Without our CNN (major 8).** Three pairs, Holm over 3, on DS2, SVDB and INCART: S-F1, sensitivity, false alarms.
5. **Ranking intervals (major 9).** 10,000 bootstrap draws of records (INCART: patients) and seeds; each draw ranks the four seed-averaged scores: 95% rank interval, share of draws ranked first, for pooled S-F1, mean and median per-record S-F1. Also: how sure is the change of order between DS2 and SVDB?
6. **Forest seeds (major 9).** Saenz-Cogollo with forest seeds 1 to 20, k = 6 and k = 3, features as in the paper; and the DS1 choice of k (1 to 20) repeated with forest seeds 1 to 10. Check first: seed 42 must give the saved predictions.
7. **Record 222 (minor 1).** Share of S beats without 232; pooled S-F1 without 232 and 222; effective number of records.
8. **INCART (minor 4).** Patient-level Wilcoxon and paired t-test on S-F1 of the patients with S beats, 6 pairs, Holm; repeated without P15. The INCART models are the paper's (no seeds).
