# Plan of notebook 37: referee report, major revision

Fixed on 2026-12-27, before any number of parts B to H was computed. **Everything is exploratory**: all main results are known. No neural network is trained. New numbers: the prevalence analysis, the RR rule, the five-method tests with the Saenz-Cogollo forest seeds. The report's numbers are claims to check.

Models. "Paper's models": Mondéjar-Guerra; Saenz-Cogollo seed 42; Wang 2020 and Zhang-style ensembles; the CNN of notebook 27 (S-F1 0.469). "All seeds": 20 Wang, 20 Zhang-style, 10 CNN, 20 forest seeds; Mondéjar-Guerra has none. The lost CNN run (0.510) is used nowhere.

- **A. Corrections (major 1 to 3).** Figure 6, Table 7 and Table 8 from the paper's models above; check that no other result still uses the 0.510 run. Orders by mean and by median per-record S-F1.
- **B. Record 232 and prevalence (major 4).** For every method and protocol: sensitivity (Se), false-positive rate (FPR = false S / non-S beats) and prevalence, with and without 232. F1 = 2 p Se / (p Se + (1 - p) FPR + p). The drop in pooled S-F1 is split into a part from prevalence and a part from Se and FPR, in both orders and as their average, with 95% intervals (10,000 draws of the other 21 records and the seeds). Also S-F1 at one fixed prevalence (3.7%, full DS2) for DS2, DS2 without 232, SVDB and INCART.
- **C. Main results from the three exact reproductions (major 7).** Pairs (3) and protocol effects (3), Holm over 3: per-record S-F1, detection, false alarms; seeds and Wilcoxon; DS2, without 232, SVDB. Protocol effect of Saenz-Cogollo on SVDB (its 6-feature forests are saved).
- **D. Detection and false alarms (major 9).** Mixed model and test with seeds side by side, ten pairs.
- **E. How much the choice of analysis matters (major 6).** Number of pairs separated for every combination of method set, test, outcome and database.
- **F. Collapse defined on DS1.** Validation S-F1 below half of the arm's median (rule of notebook 34). Protocol effect and Zhang-style against CNN without the flagged seeds, DS2 and SVDB.
- **G. RR rule as a baseline.** A beat is S if its previous RR interval divided by the mean RR of the last 5 minutes is below t; every other beat is N. t from 0.50 to 1.00 in steps of 0.01, highest pooled S-F1 on DS1. No other change after seeing DS2. DS2, SVDB, INCART; against the five methods with the Wilcoxon test (Holm over 5).
  *Added after the DS1 curve was seen, before any DS2, SVDB or INCART score of the rule:* the DS1 curve has two peaks (0.51 and about 0.79), and the higher one comes close to the edge of the grid. Second rule: t with the highest **mean per-record** S-F1 on DS1. Both rules are reported.
- **H. Cross-validation over 44 records (major 10).** Cost estimate only, from recorded training times; number of records with S beats; pairs separated in random sets of 16 and 32 SVDB records as a guide to the gain.
