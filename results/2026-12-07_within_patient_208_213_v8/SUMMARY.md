# Notebook 10 v8: within-patient vs LOSO on 208 and 213

Same chronological test beats (208: 1,157 beats / 93 F; 213: 1,353 / 140 F), 10-beat purge gap. Numbers copied from the run's printed output. The CSVs from this run stayed on the local machine.

| Subject | Model | AP within (95% CI) | AP LOSO | F1 within | F1 LOSO | Recall @5 false F/1k within | LOSO |
|---|---|---|---|---|---|---|---|
| 208 | M1_RF | 0.871 (0.796–0.935) | 0.357 | 0.830 | 0.000 | 0.570 | 0.054 |
| 208 | M2_LogReg | 0.931 (0.882–0.968) | 0.390 | 0.892 | 0.374 | 0.656 | 0.247 |
| 208 | M3_XGB | 0.884 (0.824–0.946) | 0.310 | 0.910 | 0.059 | 0.441 | 0.032 |
| 208 | M4_XGB_morph | 0.922 (0.871–0.964) | 0.254 | 0.883 | 0.057 | 0.581 | 0.075 |
| 213 | M1_RF | 0.804 (0.735–0.864) | 0.308 | 0.638 | 0.000 | 0.536 | 0.129 |
| 213 | M2_LogReg | 0.818 (0.758–0.874) | 0.277 | 0.777 | 0.400 | 0.564 | 0.036 |
| 213 | M3_XGB | 0.845 (0.785–0.901) | 0.354 | 0.784 | 0.150 | 0.686 | 0.043 |
| 213 | M4_XGB_morph | 0.823 (0.752–0.887) | 0.217 | 0.731 | 0.014 | 0.579 | 0.050 |

Shuffled-label control AP (mean of 5): 0.08–0.12 (208), 0.09–0.22 (213). The test-block F share is 0.080 (208) and 0.103 (213).

Under LOSO, missed F beats are mostly called N (208: 25–82/93, 213: 81–139/140).

`10_within_patient_208_213_diagnostics.png`: the top row shows PR curves (solid = within-patient, dashed = LOSO). The bottom row shows prob_F over the test block, with true F beats as red dots.

This figure is the original output from the run (180 dpi), meant for the manuscript's patient-shift results section.
