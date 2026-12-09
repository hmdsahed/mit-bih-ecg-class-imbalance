# Notebook 20: stronger no-label baseline (full)

Config `dc95dd5ec0`. Model M3_XGB, notebook 06 pipeline. Primary set `v2` (RR ÷ patient mean RR, causal, no absolute RR).

| protocol | set | macro-F1 | S Se | S +P | S-F1 | V-F1 | F-F1 | S-F1 without 232 |
|---|---|---|---|---|---|---|---|---|
| DS2 | v1 | 0.518 | 0.193 | 0.211 | 0.201 | 0.926 | 0.000 | 0.294 |
| DS2 | v1_noabs | 0.487 | 0.234 | 0.116 | 0.155 | 0.912 | 0.000 | 0.154 |
| DS2 | v2_median | 0.505 | 0.200 | 0.170 | 0.184 | 0.927 | 0.000 | 0.247 |
| DS2 | v2 | 0.608 | 0.912 | 0.427 | 0.582 | 0.927 | 0.001 | 0.210 |
| DS2 | v2_global | 0.620 | 0.922 | 0.482 | 0.633 | 0.924 | 0.000 | 0.250 |
| LOSO | v1 | 0.506 | 0.327 | 0.173 | 0.226 | 0.853 | 0.016 | 0.249 |
| LOSO | v2_median | 0.513 | 0.390 | 0.220 | 0.281 | 0.850 | 0.005 | 0.273 |
| LOSO | v2 | 0.570 | 0.784 | 0.360 | 0.493 | 0.857 | 0.007 | 0.276 |

Paired Δ vs v1 (bootstrap over patients, 95% CI):
* DS2 `v2`: macro-F1 +0.089 [-0.050, +0.189], S-F1 +0.381 [-0.164, +0.740]
* LOSO `v2`: macro-F1 +0.064 [-0.023, +0.141], S-F1 +0.267 [-0.049, +0.552]

v1 reproduces notebook 06: max |T diff| 0.0267, max |τ diff| 0.040.
