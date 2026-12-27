# Plan 42: the next RR interval, on and off (review comment major 6)

Written on 2026-12-27, before any model of this plan was trained. **Exploratory**: asked for by a reviewer after all published results were known. Reported whichever way it falls.

## Question

After an early beat there is often a pause, so the interval to the *next* beat helps to find S beats. Strict versions of three methods use it, two do not. Does this input explain the differences between the methods, and above all the lead of Alforja & Aban?

| Method (strict) | Published | Other arm |
|---|---|---|
| Wang 2020 | next RR minus 5-min mean, previous / next | both inputs set to 0 (same network, same start weights) |
| Mondéjar-Guerra 2019 | next RR, next RR / its 5-min mean | both columns removed from the RR SVM |
| Alforja & Aban 2026 | next RR in seconds, next / median, previous / next | the three columns removed |
| Saenz-Cogollo 2020 | none (3 features chosen on DS1) | two features of the authors' own list added: RR+1/avgRR and RR+1/RR0 |
| Zhang-style | none (previous / 5-min mean, previous / mean of last 10) | two channels added, in the same form: next / 5-min mean, next / mean of last 10 |

Only this input changes. All settings chosen earlier on DS1 stay (loss, C, SVM members, alpha, number of trees, epochs). Trained on DS1, 20 seeds (1 to 20), Mondéjar-Guerra has no seed. Nothing is chosen on test data.

## Data

DS2, SVDB and INCART (its signals can be downloaded again). The beats scored are those of the published results.

**Checks before any new score is read.** The published arm is trained again: all of Mondéjar-Guerra, Saenz-Cogollo and Zhang-style, seed 1 of Wang and of Alforja & Aban. Its decisions must be the saved ones (at most 5 beats different). For Wang and Alforja & Aban the other published seeds come from the saved files.

## Analysis

1. **Effect inside each method:** with minus without the next RR, mean per-record S-F1, own decision, test over records and seeds (`crossed_t`), 95% interval. Holm over the 5 methods, in each database. DS2 and SVDB are the main results; INCART (per patient) is a support.
2. **The order at equal information:** all five with, and all five without. Mean per-record S-F1, all pairs (Holm over 10, and over the 6 primary pairs), rank interval of Alforja & Aban.
   - "The next RR explains the lead over method X" only if, at equal information, the difference falls to half of the published one or less, in both arms where the published comparison was unequal (Saenz-Cogollo, Zhang-style), or in the arm without it where both have it (Wang, Mondéjar-Guerra).
3. **Without a threshold:** the same with per-record PR-AUC, because a removed input can also move the operating point.
4. **RR rule** (previous RR only, t = 0.81) against the five methods without the next RR: the fair comparison on equal information. Holm over 5.
5. **Record 232:** pooled S-F1 with and without it; share of its S beats found.
6. **Left open by notebook 41:** S thresholds tuned on DS1 for the published arm of Mondéjar-Guerra, Saenz-Cogollo and Zhang-style on INCART, now that probabilities exist. Same thresholds as notebook 41.

## Limits known now

* The waveform window still shows 0.28 to 0.35 s after the R peak, so a very early next beat can remain visible.
* Settings were chosen for the published arm, which can favour it a little.
* For Saenz-Cogollo and Zhang-style the added inputs are our choice, not the authors'.
